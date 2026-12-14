"""Read-only native replay of scored, published full-training Ranker cache rows."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from charged import core, full_rank_data as data
from charged.edits import identity, parse_label
from charged.symmetry import canonical_edits


def select(cache):
    """Prefer sampling both a natural and injected target from the same mapped R."""
    examples = {}
    for file in sorted((cache/"train").glob("part-*.sqlite")):
        shard = int(file.stem.split("-")[-1])
        with data.open_shard(cache,"train",shard) as conn:
            rows = data.shard_rows(conn)
        common = {}
        for row in rows:
            common.setdefault(row["query"], {})[bool(row["injected"])] = row
        for group in common.values():
            if len(group)==2:
                return [(shard,r) for r in group.values()]
        for r in rows:
            examples.setdefault(bool(r["injected"]),(shard,r))
        if len(examples)==2:
            return list(examples.values())
    raise RuntimeError("Waiting for train shards with both natural and injected examples")


def source_lines(path, keys):
    need = set(keys)
    result = {}
    with path.open("rb") as f:
        for number,line in enumerate(f,1):
            if number in need:
                result[number] = line
                if len(result)==len(need):
                    return result
    raise ValueError("Missing original .proc source row")


def check(run, cache, wide, checkpoint):
    data.runtime()
    import tensorflow.compat.v1 as tf
    from rdkit import rdBase
    from charged.graph import pack_graphs
    tf.disable_v2_behavior()
    if tf.config.list_physical_devices("GPU"):
        raise ValueError("Use a CPU-only job for this independent audit")
    sys.path.insert(0,str(wide))
    from wide_search_impl.ranker import CandidatePool
    manifest=data.read(cache/"manifest.json")
    settings=data.read(cache/"core.json")
    checkpoint_files={name:data.digest(checkpoint.parent/name) for name in settings["checkpoint"]}
    if checkpoint_files!=settings["checkpoint"]:
        raise ValueError("Scored Core checkpoint digest changed")
    if (data.digest(wide/"wide_search_impl/search.py"),data.digest(wide/"wide_search_impl/ranker.py"))!=(
            data.WIDE_SHA,data.RANKER_SHA):
        raise ValueError("Wrong wide search snapshot")
    source=Path(manifest["splits"]["train"]["source"]["path"])
    selected=select(cache)
    originals=source_lines(source,[row["row"] for _,row in selected])
    report=dict(rdkit=rdBase.rdkitVersion,tf=tf.__version__,checkpoint=str(checkpoint),
                checkpoint_sha256=checkpoint_files,inputs=str(source),source_sha256=manifest["splits"]["train"]["sha256"],
                search_sha256=data.WIDE_SHA,ranker_sha256=data.RANKER_SHA,
                manifest_sha256=data.digest(cache/"manifest.json"),rows=[])
    graph=core.make_graph(300,3,42,False,symmetry="canonical")
    saver=tf.train.Saver()
    with core.tf_session(tf) as sess, closing(data.connect_ro(cache/"input-train.sqlite")) as index:
        saver.restore(sess,str(checkpoint))
        for shard,row in selected:
            number,q=row["row"],row["query"]
            line=originals[number]
            rxn,label=line.decode().split()
            r,_,p=rxn.split(">")
            indexed=index.execute("select queries.r, labels.p, labels.edit from queries join labels using(q) where row=? and q=?",
                                  (number,q)).fetchone()
            if indexed!=(r,p,label):
                raise ValueError("Candidate row does not correspond to the original reaction")
            with closing(data.connect_ro(data.score_path(cache,"train",shard))) as scores:
                blob,=scores.execute("select logits from scores where q=?",(q,)).fetchone()
            record=core.prepare(r,"canonical")
            inputs=dict(zip(graph["inputs"],core.packed_inputs([record])))
            replay=sess.run(graph["logits"],inputs)
            cached=[a[None,...] for a in data.unpack_arrays(blob)]
            errors=[]
            for actual,want in zip(cached,replay):
                np.testing.assert_allclose(actual,want,atol=5e-4,rtol=1e-5)
                errors.append(float(np.max(np.abs(actual-want))))
            pred=next(core.predictions([record],cached))
            native=CandidatePool(pred,1500,1.)
            natural_count=len(native.candidates)
            native_hit=identity(p) in {item.product for item in native.candidates}
            assert native.native_stats["b_retained_per_size"]==100 and native_count_valid(native)
            target,injected=native.training_target(canonical_edits(r,parse_label(label)),p)
            assert (int(injected),target,natural_count,len(native.candidates))==(
                row["injected"],row["target"],row["natural_count"],row["count"])
            assert native_hit != injected
            items=native.candidates
            with data.open_shard(cache,"train",shard) as conn:
                entries=data.row_candidates(conn,row)
                for entry,c in zip(entries,items):
                    assert entry==[c.product,[list(x) for x in c.edits.bonds],[list(x) for x in c.edits.charges]]
                assert len(entries)==len(items)
                arr=data.load_row_graphs(conn,row)
                np.testing.assert_array_equal(arr[-1],np.array([c.prior for c in items],np.float32))
                pick=sorted(set([0,len(items)-1,target,*np.linspace(0,len(items)-1,min(12,len(items)),dtype=int).tolist()]))
                lookup=[0]+[i+1 for i in pick]
                ref=pack_graphs([native.reactant]+[items[i].mol for i in pick])
                for k in range(5):
                    actual=arr[k][lookup]
                    expected=ref[k] if k not in (2,3) else ref[k][...,1]
                    if k==1:
                        assert not actual[:,expected.shape[1]:].any()
                        actual=actual[:,:expected.shape[1]]
                    np.testing.assert_array_equal(actual,expected)
            report["rows"].append(dict(row=number,shard=shard,query=q,source_row_sha256=hashlib.sha256(line).hexdigest(),
                                       unique_natural=natural_count,attempted=native.attempted,invalid=native.invalid,
                                       injected=injected,target=target,natural_hit=native_hit,
                                       products_actions_and_priors_compared=len(items),graph_candidate_indices=pick,
                                       max_cpu_singleton_vs_cache_logit_abs_error=errors))
    report["passed"]=True
    path=run/"cache-acceptance.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2)+"\n")
    tmp.replace(path)
    print(json.dumps(report))


def native_count_valid(native):
    return native.native_stats["ncore"]==16 and 0<len(native.candidates)<=1500 and native.attempted<=18000


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    check(run,run/"cache",run/"source",run/"core-epoch15/model-329160")
