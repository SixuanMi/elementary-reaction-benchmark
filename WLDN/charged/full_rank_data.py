"""Prepare a streaming, shared-reactant native Coley Ranker cache for QMER-7."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from functools import lru_cache
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RDKIT = "2026.03.1"
BUDGET = 1500
PER_SIZE = 100
BLOCK = 96
VERSION = 1
WIDE_SHA = "bcacb1544e824e027a93852e19122afb032f533848e7966804ddc4529f98e008"
RANKER_SHA = "ab7d4fa79508fbcfae699bc3197534f10dc76fb8f909f552b46a19dd94086a69"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            sha.update(data)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text())


@contextmanager
def lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def bind(path, value):
    with lock(path.with_suffix(".lock")):
        if path.exists():
            if read(path) != value:
                raise ValueError(f"Input or settings changed: {path}")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
            tmp.replace(path)


def connect_ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


@contextmanager
def make_db(path):
    """An interrupted or concurrent producer never exposes a partial SQLite file."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with lock(path.with_suffix(".lock")):
        if path.is_file():
            yield None
            return
        with tempfile.TemporaryDirectory(prefix=".building-", dir=path.parent) as tmp:
            name = Path(tmp) / path.name
            with closing(sqlite3.connect(name)) as db:
                db.execute("pragma journal_mode=off")
                db.execute("pragma synchronous=off")
                db.execute("pragma temp_store=FILE")
                db.execute("pragma cache_size=-32768")
                yield db
                db.commit()
            name.replace(path)


def metadata(db):
    return json.loads(db.execute("select data from meta").fetchone()[0])


def save_metadata(db, value):
    db.execute("create table meta(data text not null)")
    db.execute("insert into meta values (?)", (json.dumps(value, sort_keys=True),))


def file_stamp(source):
    st = source.stat()
    return dict(path=str(source.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def index_split(args, split):
    source = getattr(args, split).resolve()
    stamp = file_stamp(source)
    path = args.cache / f"input-{split}.sqlite"
    with make_db(path) as db:
        if db is None:
            with closing(connect_ro(path)) as previous:
                meta = metadata(previous)
            if (meta["source"], meta["seed"], meta["queries_per_shard"], meta["version"]) != (
                    stamp, args.seed, args.queries_per_shard, VERSION):
                raise ValueError(f"Cached source/seed/shard settings differ: {path}")
            return meta
        db.execute("create table queries(q integer primary key, r text not null unique, shard integer not null)")
        db.execute("create table labels(row integer primary key, q integer not null, p text not null, edit text not null)")
        sha = hashlib.sha256()
        row = 0
        seed = str(args.seed).encode() + b"\0"
        with source.open("rb") as f:
            for row, line in enumerate(f, 1):
                sha.update(line)
                rxn, label = line.decode().split()
                r, _, p = rxn.split(">")
                hit = db.execute("select q from queries where r=?", (r,)).fetchone()
                if hit is None:
                    bucket = int.from_bytes(hashlib.blake2b(seed + r.encode(), digest_size=8).digest(), "big") >> 1
                    q = db.execute("insert into queries(r,shard) values (?,?)", (r, bucket)).lastrowid
                else:
                    q = hit[0]
                db.execute("insert into labels values(?,?,?,?)", (row, q, p, label))
                if row % 100000 == 0:
                    print(f"indexed {split} {row:,} source rows", flush=True)
        if row == 0 or stamp != file_stamp(source):
            raise ValueError(f"Empty or changing input: {source}")
        queries = db.execute("select count(*) from queries").fetchone()[0]
        shards = math.ceil(queries / args.queries_per_shard)
        db.execute("update queries set shard=shard % ?", (shards,))
        db.execute("create index query_shard on queries(shard,q)")
        db.execute("create index query_labels on labels(q,row)")
        meta = dict(version=VERSION, split=split, rows=row, queries=queries, shards=shards,
                    queries_per_shard=args.queries_per_shard, source=stamp, sha256=sha.hexdigest(), seed=args.seed)
        save_metadata(db, meta)
        return meta


def index(args):
    args.cache.mkdir(exist_ok=True, parents=True)
    splits = {split: index_split(args, split) for split in ("train", "val")}
    bind(args.cache / "manifest.json", dict(version=VERSION, seed=args.seed, rdkit=RDKIT, splits=splits,
         per_size=PER_SIZE, budget=BUDGET, attempt_limit=12*BUDGET, lambda_q=1.,
         archived_search=WIDE_SHA, archived_ranker=RANKER_SHA))
    print(json.dumps(splits), flush=True)


def shard_path(cache, split, shard):
    return Path(cache) / split / f"part-{shard:05d}.sqlite"


def score_path(cache, split, shard):
    return shard_path(Path(cache) / "scores", split, shard)


def shard_range(args):
    info = read(args.cache / "manifest.json")["splits"][args.split]
    end = info["shards"] if args.end is None else args.end
    if not 0 <= args.first <= end <= info["shards"] or args.stride <= 0:
        raise ValueError("Invalid shard range")
    return range(args.first, end, args.stride)


def pack_arrays(*arrays):
    buf = io.BytesIO()
    np.savez(buf, *arrays)
    return zlib.compress(buf.getvalue(), 1)


def unpack_arrays(blob):
    with np.load(io.BytesIO(zlib.decompress(blob)), allow_pickle=False) as z:
        return tuple(z[f"arr_{i}"] for i in range(len(z.files)))


def runtime():
    from rdkit import RDLogger, rdBase
    if rdBase.rdkitVersion != RDKIT:
        raise ValueError(f"QMER-7 requires RDKit {RDKIT}, found {rdBase.rdkitVersion}")
    RDLogger.DisableLog("rdApp.warning")
    sys.path.insert(0, os.environ.get("COLEY_RUNTIME", str(ROOT)))


def score(args):
    from . import core
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    config = read(args.checkpoint.parent / "config.json")
    seed = read(args.cache / "manifest.json")["seed"]
    if (config["hidden"], config["depth"], config["symmetry"], config["seed"], config["charge_head_input"],
            config["tensorflow"], config["rdkit"]) != (
            300, 3, "canonical", seed, "shared_kernel_and_atom_features", tf.__version__, RDKIT):
        raise ValueError("Unexpected frozen Core configuration or framework")
    if not args.allow_cpu and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("GPU unavailable; --allow-cpu enables an explicit CPU run")
    ckfiles = [Path(str(args.checkpoint) + ".index"), *sorted(args.checkpoint.parent.glob(args.checkpoint.name+".data-*"))]
    if len(ckfiles) < 2:
        raise ValueError("Incomplete frozen Core checkpoint")
    spec = dict(checkpoint={p.name: digest(p) for p in ckfiles}, config=config,
                core_sha=digest(ROOT/"charged/core.py"), symmetry_sha=digest(ROOT/"charged/symmetry.py"),
                manifest_sha=digest(args.cache/"manifest.json"))
    if getattr(args, "selection", None) is not None:
        from .formal_core import verify_selection
        locked = verify_selection(args.selection.parent, seed)
        if args.selection.name != "selection.json" or (
                args.checkpoint.resolve() != (args.selection.parent / locked["prefix"]).resolve() or
                spec["checkpoint"] != locked["checkpoint_sha256"]):
            raise ValueError("Scoring checkpoint differs from formal Core selection")
        spec["selection_sha256"] = digest(args.selection)
    bind(args.cache/"core.json", spec)
    model = core.make_graph(300, 3, seed, False, symmetry="canonical")
    saver = tf.train.Saver()
    with closing(connect_ro(args.cache / f"input-{args.split}.sqlite")) as source, core.tf_session(tf) as sess:
        saver.restore(sess, str(args.checkpoint))
        for shard in shard_range(args):
            path = score_path(args.cache, args.split, shard)
            with make_db(path) as out:
                if out is None:
                    with closing(connect_ro(path)) as existing:
                        meta = metadata(existing)
                    if (meta["split"], meta["shard"], meta["core_sha"]) != (
                            args.split, shard, digest(args.cache/"core.json")):
                        raise ValueError(f"Cannot reuse scores from a different Core: {path}")
                    continue
                out.execute("create table scores(q integer primary key, logits blob not null)")
                queries = source.execute("select q,r from queries where shard=? order by q", (shard,))
                count = 0
                while rows := queries.fetchmany(args.batch_size):
                    records = [core.prepare(r, "canonical") for _,r in rows]
                    inputs = dict(zip(model["inputs"], core.packed_inputs(records)))
                    bonds, charges = sess.run(model["logits"], inputs)
                    if not np.isfinite(bonds).all() or not np.isfinite(charges).all():
                        raise ValueError("Nonfinite Core scores")
                    for j, (q, _) in enumerate(rows):
                        n = len(records[j].ids)
                        out.execute("insert into scores values(?,?)", (q, pack_arrays(bonds[j,:n,:n], charges[j,:n])))
                    count += len(rows)
                save_metadata(out, dict(split=args.split, shard=shard, queries=count,
                                        core_sha=digest(args.cache/"core.json")))
            print(f"scored {args.split}/{shard}: {count} distinct reactants", flush=True)


def encode_graph_block(mols, priors, n_bonds):
    """Store native feature vectors in a block-local dictionary without changing their values."""
    from .graph import features
    maps = sorted(a.GetAtomMapNum() for a in mols[0].GetAtoms())
    positions = {v:i for i,v in enumerate(maps)}
    n = len(maps)
    if len(positions) != n or n >= 65536 or n_bonds >= 65536:
        raise ValueError("Map inventory exceeds graph representation")
    g = len(mols)
    atom_codes = np.empty((g,n), np.uint16)
    bond_codes = np.zeros((g,n_bonds), np.uint8)
    index_type = np.uint8 if max(n,n_bonds) <= 256 else np.uint16
    neighbor = np.zeros((g,n,features.max_nb), index_type)
    edge = np.zeros_like(neighbor)
    degree = np.empty((g,n), np.uint8)
    lookup, vectors = {}, []
    bond_types = {kind: 1 << i for i,kind in enumerate(features.bond_types)}
    for k,mol in enumerate(mols):
        seen = []
        for a in mol.GetAtoms():
            i = positions[a.GetAtomMapNum()]
            seen.append(i)
            q = a.GetFormalCharge()
            signature = (a.GetAtomicNum(), q, a.GetDegree(), a.GetExplicitValence(), a.GetImplicitValence(), a.GetIsAromatic(), a.GetSymbol())
            code = lookup.get(signature)
            if code is None:
                v = features.atom_features(a)
                if abs(q) > 3:
                    begin = len(features.elem_list)
                    v[begin:begin+7] = 0
                    v[begin + (6 if q > 0 else 0)] = abs(q)-2
                if v.max() > 255 or len(vectors) >= 65536:
                    raise ValueError("Atom feature exceeds compact representation")
                code = len(vectors)
                vectors.append(v.astype(np.uint8))
                lookup[signature] = code
            atom_codes[k,i] = code
        if len(seen) != n or len(set(seen)) != n:
            raise ValueError("Candidate changed atom inventory")
        counts = [0] * n
        for b in mol.GetBonds():
            i,j = positions[b.GetBeginAtom().GetAtomMapNum()], positions[b.GetEndAtom().GetAtomMapNum()]
            e = b.GetIdx()
            bond_codes[k,e] = bond_types.get(b.GetBondType(), 0) | (int(b.IsInRing()) << 4)
            for src,dst in ((i,j),(j,i)):
                d = counts[src]
                if d >= features.max_nb:
                    raise ValueError("Degree exceeds Coley neighbor width")
                neighbor[k,src,d] = dst
                edge[k,src,d] = e
                counts[src] += 1
        degree[k] = counts
    if len(vectors) <= 256:
        atom_codes = atom_codes.astype(np.uint8)
    return pack_arrays(atom_codes, np.array(vectors), bond_codes, neighbor, edge, degree, np.array(priors,np.float32))


# Multiple reaction records reuse blocks from the same natural candidate pool.
# Cache compact immutable inputs only. Advanced indexing below gives each row its own outputs.
unpack_graph_block = lru_cache(maxsize=2048)(unpack_arrays)


def uncompress_graph(blob, offsets):
    at, table, bonds, neighbor, edge, degree, prior = unpack_graph_block(blob)
    return (table[at[offsets]], (bonds[offsets,...,None] >> np.arange(5, dtype=np.uint8)) & 1,
            neighbor[offsets], edge[offsets], degree[offsets], prior[offsets])


def init_worker(wide):
    global Pool
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    sys.path.insert(0, str(wide))
    from wide_search_impl.ranker import CandidatePool
    Pool = CandidatePool


def build_query(task):
    from .core import predictions, Record
    from .edits import identity, parse, parse_label
    from .symmetry import canonical_edits
    split, q, r, blob, labels = task
    rmol = parse(r)
    ids = tuple(sorted(a.GetAtomMapNum() for a in rmol.GetAtoms()))
    orders = {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))): b.GetBondTypeAsDouble()
              for b in rmol.GetBonds()}
    record = Record(r,r,ids,orders,(),symmetry="canonical")
    logits = tuple(a[None,...] for a in unpack_arrays(blob))
    prediction = next(predictions([record], logits))
    pool = Pool(prediction, BUDGET, 1.)
    if (pool.native_stats["b_retained_per_size"],pool.native_stats["ncore"]) != (PER_SIZE,16):
        raise ValueError("Frozen Coley candidate search settings changed")
    items = list(pool.candidates)
    natural = len(items)
    native_ids = {c.product:i for i,c in enumerate(items)}
    if len(native_ids) != natural or not 1 <= natural <= BUDGET or pool.attempted > 12*BUDGET:
        raise ValueError("Invalid or duplicate natural pool")
    rows = []
    extra = {}
    identities = {}
    for row,p,label in labels:
        if p not in identities:
            identities[p] = identity(p)
        native = native_ids.get(identities[p])
        count, target, injected, gold_graph = natural,native,False,None
        if split == "train" and native is None:
            key = (p,label)
            if key not in extra:
                gold = canonical_edits(r, parse_label(label))
                candidate = pool.make_candidate(gold)
                if candidate.product != identities[p]:
                    raise ValueError(f"Gold replay failed for {split} row {row}")
                items.append(candidate)
                extra[key] = len(items)  # zero-based graph index, including reactant
            gold_graph = extra[key]
            count = min(BUDGET,natural+1)
            target, injected = count-1,True
        rows.append((row,q,len(ids),count,target,int(injected),natural,gold_graph))
    mols = [rmol] + [c.mol for c in items]
    priors = [0.] + [c.prior for c in items]
    n_bonds = max(1,max(m.GetNumBonds() for m in mols))
    chunks = [encode_graph_block(mols[i:i+BLOCK],priors[i:i+BLOCK],n_bonds) for i in range(0,len(mols),BLOCK)]
    candidates = [[c.product,c.edits.bonds,c.edits.charges] for c in items]
    data = zlib.compress(json.dumps(candidates,separators=(",",":")).encode(),1)
    return (q,r,natural,pool.attempted,pool.invalid,data),rows,chunks


def wait_path(path, seconds):
    start = time.monotonic()
    while not path.exists():
        if seconds >= 0 and time.monotonic() - start >= seconds:
            raise FileNotFoundError(f"Waiting for upstream shard: {path}")
        time.sleep(3)


def search(args):
    wide = args.wide.resolve()
    package = wide / "wide_search_impl"
    if digest(package/"search.py") != WIDE_SHA or digest(package/"ranker.py") != RANKER_SHA:
        raise ValueError("Unexpected wide search source; use archived medium-native-100x1500 implementation")
    if (package/"edits.py").read_text().strip() != "from charged.edits import *":
        raise ValueError("Unexpected wide-search edit implementation")
    wait_path(args.cache/"core.json",args.wait_seconds)
    spec = dict(wide_search=WIDE_SHA, native_ranker=RANKER_SHA, core_sha=digest(args.cache/"core.json"),
                manifest_sha=digest(args.cache/"manifest.json"), rdkit=RDKIT, format_version=VERSION,
                code={name:digest(ROOT/"charged"/(name+".py")) for name in ("edits","graph","symmetry")},
                chemistry_sha=digest(ROOT/"charged/chemistry.py"))
    bind(args.cache/"search.json",spec)
    search_sha = digest(args.cache/"search.json")
    with closing(connect_ro(args.cache/f"input-{args.split}.sqlite")) as src, ProcessPoolExecutor(
            args.workers, initializer=init_worker, initargs=(wide,)) as workers:
        for shard in shard_range(args):
            scorefile = score_path(args.cache,args.split,shard)
            wait_path(scorefile,args.wait_seconds)
            path = shard_path(args.cache,args.split,shard)
            with make_db(path) as out:
                if out is None:
                    with closing(connect_ro(path)) as existing:
                        meta = metadata(existing)
                    if (meta["split"], meta["shard"], meta["search_sha"]) != (args.split, shard, search_sha):
                        raise ValueError(f"Cannot reuse a different candidate pool: {path}")
                    continue
                out.execute("create table queries(q integer primary key,r text not null,natural integer not null,attempted integer not null,invalid integer not null,candidates blob not null)")
                out.execute("create table rows(row integer primary key,query integer,atoms integer,count integer,target integer,injected integer,natural_count integer,gold_graph integer)")
                out.execute("create table chunks(q integer, block integer, graphs blob not null,primary key(q,block)) without rowid")
                count, samples, legal = 0,0,0
                with closing(connect_ro(scorefile)) as scores:
                    info = metadata(scores)
                    if (info["split"],info["shard"],info["core_sha"]) != (args.split,shard,spec["core_sha"]):
                        raise ValueError(f"Mismatched logits in {scorefile}")
                    def tasks():
                        for q,r in src.execute("select q,r from queries where shard=? order by q",(shard,)):
                            blob, = scores.execute("select logits from scores where q=?",(q,)).fetchone()
                            labels = src.execute("select row,p,edit from labels where q=? order by row",(q,)).fetchall()
                            yield args.split,q,r,blob,labels
                    # Pool.map eagerly queues the whole input. Bound in-flight query inputs/results even with large shards.
                    from collections import deque
                    stream = iter(tasks())
                    pending = deque()
                    for task in stream:
                        pending.append(workers.submit(build_query,task))
                        if len(pending) >= 2*args.workers:
                            query,rows,chunks = pending.popleft().result()
                            insert_query(out,query,rows,chunks)
                            count += 1
                            samples += len(rows)
                            legal += query[2]
                    for future in pending:
                        query,rows,chunks = future.result()
                        insert_query(out,query,rows,chunks)
                        count += 1
                        samples += len(rows)
                        legal += query[2]
                if count != info["queries"]:
                    raise ValueError("Mismatched upstream shard size")
                meta = dict(split=args.split,shard=shard,queries=count,rows=samples,natural_candidates=legal,
                            search_sha=search_sha)
                save_metadata(out,meta)
            print(json.dumps(meta),flush=True)


def insert_query(db,query,rows,chunks):
    db.execute("insert into queries values(?,?,?,?,?,?)",query)
    db.executemany("insert into rows values(?,?,?,?,?,?,?,?)",rows)
    db.executemany("insert into chunks values(?,?,?)",((query[0],i,block) for i,block in enumerate(chunks)))


@contextmanager
def open_shard(cache, split, shard):
    with closing(connect_ro(shard_path(cache,split,shard))) as db:
        info = metadata(db)
        if (info["split"],info["shard"],info["search_sha"]) != (split,shard,digest(Path(cache)/"search.json")):
            raise ValueError("Mismatched Ranker shard")
        yield db


def shard_rows(conn):
    cursor = conn.execute("select row,query,atoms,count,target,injected,natural_count,gold_graph from rows order by row")
    names = [k[0] for k in cursor.description]
    return [dict(zip(names,values)) for values in cursor]


def row_graph_ids(row, indices):
    candidates = np.arange(row["count"],dtype=np.int64) if indices is None else np.asarray(indices,dtype=np.int64)
    if candidates.ndim != 1 or np.any(candidates < 0) or np.any(candidates >= row["count"]):
        raise IndexError("Candidate indices outside row")
    gids = candidates+1
    if row["injected"]:
        gids[candidates==row["target"]] = row["gold_graph"]
    return np.concatenate(([0],gids))


def load_row_graphs(conn, row, indices=None):
    """Return reactant + requested candidate features (only candidates have a prior)."""
    graph_ids = row_graph_ids(row,indices)
    blocks = graph_ids // BLOCK
    result = None
    for block in np.unique(blocks):
        positions = np.flatnonzero(blocks==block)
        blob, = conn.execute("select graphs from chunks where q=? and block=?",(row["query"],int(block))).fetchone()
        part = uncompress_graph(blob,graph_ids[positions] % BLOCK)
        if result is None:
            result = [np.empty((len(graph_ids),*a.shape[1:]),a.dtype) for a in part]
        for dest,arr in zip(result,part):
            dest[positions] = arr
    result[-1] = result[-1][1:]
    return tuple(result)


def row_candidates(conn, row, indices=None):
    """Audit product identities and representative B/Q actions in the same order as returned graphs."""
    blob, = conn.execute("select candidates from queries where q=?",(row["query"],)).fetchone()
    entries = json.loads(zlib.decompress(blob))
    return [entries[i-1] for i in row_graph_ids(row,indices)[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    ix = sub.add_parser("index")
    ix.add_argument("--train",type=Path,required=True)
    ix.add_argument("--val",type=Path,required=True)
    ix.add_argument("--queries-per-shard",type=int,default=128)
    ix.add_argument("--seed",type=int,default=42)
    sc = sub.add_parser("score")
    sc.add_argument("--checkpoint",type=Path,required=True)
    sc.add_argument("--selection",type=Path,help="Validation-only Core selection.json (required for formal runs)")
    sc.add_argument("--batch-size",type=int,default=128)
    sc.add_argument("--allow-cpu",action="store_true")
    se = sub.add_parser("search")
    se.add_argument("--wide",type=Path,default=ROOT/"runs/medium-native-100x1500-20261128-01")
    se.add_argument("--workers",type=int,default=20)
    se.add_argument("--wait-seconds",type=int,default=-1)
    for cmd in (ix,sc,se):
        cmd.add_argument("--cache",type=Path,required=True)
    for cmd in (sc,se):
        cmd.add_argument("--split",choices=("train","val"),required=True)
        cmd.add_argument("--first",type=int,default=0)
        cmd.add_argument("--end",type=int)
        cmd.add_argument("--stride",type=int,default=1)
    args = parser.parse_args()
    if min(getattr(args,k,1) for k in ("queries_per_shard","batch_size","workers")) < 1:
        parser.error("Batch, shard, and worker sizes must be positive")
    if args.command == "index":
        index(args)
    else:
        runtime()
        (score if args.command=="score" else search)(args)


if __name__ == "__main__":
    main()
