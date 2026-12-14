"""Prepare retryable canonical Core tensor shards on CPU and prefetch them during training."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

import numpy as np
from rdkit import rdBase

from . import core
from .edits import CHEMISTRY_PATH
from .medium_core import setup_runtime

VERSION = 1
DTYPES = tuple(np.dtype(t) for t in ("<f4", "<f4", "<i4", "<i4", "<i4", "<f4", "<f4", "<f4", "<f4"))


@contextmanager
def atomic_writer(path):
    tmp = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    try:
        with tmp as f:
            yield f
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_json(path, value):
    with atomic_writer(path) as f:
        f.write((json.dumps(value, sort_keys=True) + "\n").encode())


def digest_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            sha.update(block)
    return sha.hexdigest()


def encode_batch(lines):
    rows = [core.read_row(line) for line in lines]
    records = [core.prepare(r, "canonical") for r, _ in rows]
    edits = [core.training_edits(record, target) for record, (_, target) in zip(records, rows)]
    tensors = core.packed_inputs(records) + list(core.targets(records, edits))
    if len(tensors) != len(DTYPES):
        raise ValueError("Unexpected Core tensor schema")
    shapes = json.dumps([a.shape for a in tensors], separators=(",", ":")).encode()
    # One compressed record per minibatch, with contiguous native feed tensors.
    # The backing bytes remain alive through the NumPy views returned by decode_batch.
    raw = [np.asarray(a, dtype=dtype).tobytes() for a, dtype in zip(tensors, DTYPES)]
    return zlib.compress(b"".join([shapes, b"\n", *raw]), level=1)


def decode_batch(record):
    raw = zlib.decompress(record)
    i = raw.index(b"\n")
    shapes = json.loads(raw[:i])
    if len(shapes) != len(DTYPES):
        raise ValueError("Unexpected Core tensor count in cache")
    cursor = i + 1
    tensors = []
    for dtype, shape in zip(DTYPES, shapes):
        count = int(np.prod(shape))
        a = np.frombuffer(raw, dtype=dtype, count=count, offset=cursor).reshape(shape)
        tensors.append(a)
        cursor += a.nbytes
    if cursor != len(raw):
        raise ValueError("Invalid Core tensor payload length")
    return tuple(tensors)


def pack_shard(task):
    path, source, offsets, batch_size = task
    meta_path = path.with_suffix(".json")
    # Disjoint parts do not contend. A repeated invocation for the same part
    # can reuse the first worker's atomically published bytes.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if meta_path.exists() and path.exists():
            saved = json.loads(meta_path.read_text())
            if saved["rows"] == len(offsets) and digest_file(path) == saved["sha256"]:
                return
        ends = [0]
        sha = hashlib.sha256()
        with source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data, atomic_writer(path) as out:
            for start in range(0, len(offsets), batch_size):
                lines = []
                for offset in offsets[start:start+batch_size]:
                    data.seek(int(offset))
                    lines.append(data.readline().decode())
                encoded = encode_batch(lines)
                sha.update(encoded)
                out.write(encoded)
                ends.append(out.tell())
        write_json(meta_path, dict(file=path.name, rows=len(offsets), ends=ends, sha256=sha.hexdigest()))


def feature_fingerprint():
    import inspect
    from rexgen_direct.core_wln_global import ioutils_direct, mol_graph
    from rexgen_direct import smiles
    from . import edits, symmetry
    modules = [core, edits, symmetry, ioutils_direct, mol_graph, smiles]
    return {mod.__name__: digest_file(Path(inspect.getfile(mod))) for mod in modules} | {
        "qmer_chemistry": digest_file(CHEMISTRY_PATH),
        "cache_builder": digest_file(Path(__file__)),
    }


def source_index(path, seed):
    with path.open("rb") as src:
        offsets, sha = core.index_rows(src)
    order = np.frombuffer(offsets, dtype=np.uint64)
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    return order, dict(path=str(path.resolve()), sha256=sha, bytes=path.stat().st_size, rows=len(order))


def prepare(args):
    os.environ.setdefault("WLDN_KEEP_H", "1")
    setup_runtime()
    args.cache.mkdir(parents=True, exist_ok=True)
    order, sources = {}, {}
    for split, path in (("train", args.train), ("val", args.val)):
        order[split], sources[split] = source_index(path, args.seed if split == "train" else None)
    if args.preparation:
        accepted = json.loads(args.preparation.read_text())
        for name, measured in sources.items():
            declared = accepted["splits"][name]
            if not accepted["passed"] or any(measured[k] != declared[k] for k in ("rows", "sha256")):
                raise ValueError(f"{name}: source does not match the accepted preparation manifest")
    spec = dict(version=VERSION, batch_size=args.batch_size, batches_per_shard=args.batches_per_shard,
                seed=args.seed, symmetry="canonical", rdkit=rdBase.rdkitVersion, numpy=np.__version__,
                implementation=feature_fingerprint(), sources=sources)
    with (args.cache / "spec.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = args.cache / "spec.json"
        if target.exists():
            if json.loads(target.read_text()) != spec:
                raise ValueError("Existing cache uses different source files, features or settings")
        else:
            write_json(target, spec)
    batch = args.batch_size
    shard_size = batch * args.batches_per_shard
    for split in ("train", "val"):
        entries = []
        if not args.finalize:
            indices = range(args.part, (len(order[split])+shard_size-1)//shard_size, args.parts)
            tasks = [(args.cache / f"{split}-{i:05d}.bin", Path(sources[split]["path"]),
                      order[split][i*shard_size : (i+1)*shard_size], batch) for i in indices]
            with ProcessPoolExecutor(args.workers, initializer=setup_runtime) as pool:
                for done, _ in enumerate(pool.map(pack_shard, tasks), 1):
                    if done % 8 == 0 or done == len(tasks):
                        print(f"{split} part {args.part}: {done}/{len(tasks)} shards", flush=True)
        if args.finalize or args.parts == 1:
            for start in range(0, len(order[split]), shard_size):
                path = args.cache / f"{split}-{start//shard_size:05d}.bin"
                record = json.loads(path.with_suffix(".json").read_text())
                expected_rows = min(shard_size,len(order[split])-start)
                if (record["file"] != path.name or record["rows"] != expected_rows
                        or len(record["ends"]) != (expected_rows+batch-1)//batch+1
                        or record["ends"][0] != 0 or record["ends"][-1] != path.stat().st_size
                        or digest_file(path) != record["sha256"]):
                    raise ValueError(f"Incomplete shard: {path}")
                entries.append(record)
            spec.setdefault("splits", {})[split] = dict(rows=len(order[split]),
                                                       batches=(len(order[split])+batch-1)//batch, shards=entries)
    if args.finalize or args.parts == 1:
        write_json(args.cache / "manifest.json", spec)
        print("Completed", {k:(v["rows"],v["batches"]) for k,v in spec["splits"].items()}, flush=True)


def read_manifest(cache):
    doc = json.loads((Path(cache) / "manifest.json").read_text())
    if doc["version"] != VERSION or doc["rdkit"] != rdBase.rdkitVersion or doc["symmetry"] != "canonical":
        raise ValueError("Unsupported cache version, RDKit or feature mode")
    return doc


def iter_batches(cache, manifest, split, seed, epoch, start_batch=0, prefetch=4):
    """Yield the same epoch suffix after restore; keep at most prefetch decoded batches in flight."""
    info = manifest["splits"][split]
    if prefetch < 1 or not 0 <= start_batch <= info["batches"]:
        raise ValueError("Bad prefetch count or epoch cursor")
    shards = info["shards"]
    shard_order = list(range(len(shards)))
    if split == "train":
        np.random.default_rng(np.random.SeedSequence([seed,epoch,0])).shuffle(shard_order)

    def records():
        skip = start_batch
        for i in shard_order:
            shard = shards[i]
            ends = shard["ends"]
            n = len(ends)-1
            if skip >= n:
                skip -= n
                continue
            indices = list(range(n))
            if split == "train":
                np.random.default_rng(np.random.SeedSequence([seed,epoch,1,i])).shuffle(indices)
            packed = memoryview((Path(cache)/shard["file"]).read_bytes())
            if hashlib.sha256(packed).hexdigest() != shard["sha256"]:
                raise ValueError(f"Bad shard checksum: {shard['file']}")
            for j in indices[skip:]:
                yield packed[ends[j]:ends[j+1]]
            skip = 0

    with ThreadPoolExecutor(max_workers=prefetch) as workers:
        queue = deque()
        for record in records():
            queue.append(workers.submit(decode_batch, record))
            if len(queue) >= prefetch:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, help="Accepted WLDN preparation.json with row counts and content hashes")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batches-per-shard", type=int, default=32)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0, help="Zero-based part number")
    parser.add_argument("--finalize", action="store_true", help="Verify shard completion and publish manifest.json")
    args = parser.parse_args()
    if min(args.workers,args.batch_size,args.batches_per_shard,args.parts)<1 or not 0<=args.part<args.parts or args.seed<0:
        parser.error("Expected positive sizes, a nonnegative seed and 0 <= part < parts")
    prepare(args)


if __name__ == "__main__":
    main()
