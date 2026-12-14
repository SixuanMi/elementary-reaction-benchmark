"""Precompute R-only validation pools on CPU and train full-size RankDiff in grouped batches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
import shutil
import tarfile
from tempfile import TemporaryDirectory
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import rdBase

from .edits import identity, parse_label
from .graph import RankDiff, pack_graphs
from .medium_rank_graph import BatchedRankDiff, batches, pack_batch
from .ranker import CandidatePool


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare_row(task):
    folder, row, raw_pred, label, budget = task
    key = f"{row:06d}"
    tensor_path = folder / (key+".npz")
    detail_path = folder / (key+".json")
    if tensor_path.exists() and detail_path.exists():
        return read(detail_path)["summary"]
    pred = json.loads(raw_pred)
    pool = CandidatePool(pred, budget, 1.)
    target, injected = None, False
    if label is not None:
        rxn, bqh = label.split()
        reactant, _, target_smiles = rxn.split(">")
        if pred["reactant"] != reactant:
            raise ValueError(f"Training reactant mismatch at row {row}")
        gold = parse_label(bqh)
        if pred.get("symmetry") == "canonical":
            from .symmetry import canonical_edits
            gold = canonical_edits(reactant, gold)
        target, injected = pool.training_target(gold, target_smiles)
    items = pool.candidates
    at, bo, an, bn, degree = pack_graphs([pool.reactant]+[c.mol for c in items])
    if max(at.max(), bo.max(), degree.max()) > 255 or max(at.shape[1],bo.shape[1]) >= 65536:
        raise ValueError("Candidate graph exceeds packed representation")
    compact = dict(atom=at.astype("u1"),bond=bo.astype("u1"),neighbor=an[:,:,:,1].astype("u2"),
                   edge=bn[:,:,:,1].astype("u2"),degree=degree.astype("u1"),
                   prior=np.asarray([c.prior for c in items],np.float32))
    tmp = tensor_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**compact)
    tmp.replace(tensor_path)
    summary = dict(row=row,key=key,count=len(items),atoms=at.shape[1],target=target,injected=injected)
    b,q = pool.logit_sums(pool.direct)
    direct = dict(**pool.direct.as_dict(),product=pool.direct_key,error=pool.direct_error,
                  prior=b+q,bond_logit_sum=b,charge_logit_sum=q,lambda_q=1.,
                  score=None,graph_score=None,rank=None)
    metadata = dict(summary=summary, reactant=pred["reactant"],direct=direct,
                    candidates=[dict(product=c.product,**c.edits.as_dict(),prior=c.prior,
                                     bond_logit_sum=c.bond_logit_sum,charge_logit_sum=c.charge_logit_sum,
                                     lambda_q=1.) for c in items],
                    attempted=pool.attempted,invalid=pool.invalid,unique_valid=len(items))
    save(detail_path,metadata)
    return summary


def cpu_worker():
    rdBase.DisableLog("rdApp.warning")


def prepare(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec=dict(proposal_sha256=digest(args.proposals),labels_sha256=digest(args.labels) if args.labels else None,
                  budget=args.budget,rdkit=rdBase.rdkitVersion,lambda_q=1.,
                  source_sha256={p:digest(Path(__file__).with_name(p+".py")) for p in
                                 ("medium_rank","medium_rank_graph","graph","ranker","search","edits","symmetry")})
        if (args.out/"spec.json").exists() and read(args.out/"spec.json") != spec:
            raise ValueError("Cache path already contains a different preparation")
        save(args.out/"spec.json",spec)
        proposals = args.proposals.read_text().splitlines()
        labels = args.labels.read_text().splitlines() if args.labels else [None]*len(proposals)
        if not proposals or len(proposals)!=len(labels):
            raise ValueError("Expected matched nonempty proposals and labels")
        tasks = ((args.out,i,p,l,args.budget) for i,(p,l) in enumerate(zip(proposals,labels),1))
        rows = []
        start = monotonic()
        with ProcessPoolExecutor(max_workers=args.workers,initializer=cpu_worker) as ex:
            for summary in ex.map(prepare_row,tasks,chunksize=1):
                rows.append(summary)
                if len(rows)%64==0:
                    print(f"prepared {len(rows)}/{len(proposals)} pools in {monotonic()-start:.1f}s",flush=True)
        result=dict(spec=spec,rows=rows,seconds=monotonic()-start,completed_utc=stamp(),
                    count=len(rows),total_candidates=sum(r["count"] for r in rows),
                    gold_injected=sum(r["injected"] for r in rows))
        tmp = args.out/"graphs.tar.tmp"
        with tarfile.open(tmp,"w") as archive:
            for r in rows:
                name=r["key"]+".npz"
                archive.add(args.out/name,arcname=name,recursive=False)
        tmp.replace(args.out/"graphs.tar")
        save(args.out/"manifest.json",result)
        print("prepared",args.out,result["count"],result["total_candidates"],flush=True)


def tf_config(tf):
    config=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)
    config.gpu_options.allow_growth=True
    return config


def equivalence(tf, prefix, cache, rows, expected, args):
    # Restore a native single-reaction RankDiff and compare all logits. This
    # independently checks variable names, averaged multiclass losses and
    # graph-index offsets in at least one actual multi-reaction batch.
    with tf.Graph().as_default():
        standard=RankDiff(args.hidden,args.depth,args.lr)
        with tf.Session(config=tf_config(tf)) as session:
            standard.saver.restore(session,str(prefix))
            graph_errors, score_errors, losses = [], [], []
            for r in rows:
                arrays, prior, *_ = pack_batch(cache,[r])
                feed = dict(zip(standard.inputs,arrays))
                feed.update({standard.prior:prior, standard.target:r["target"]})
                graph, scores, loss = session.run([standard.graph_score,standard.score,standard.loss],feed)
                offset = sum(len(x) for x in graph_errors)
                sl = slice(offset,offset+r["count"])
                for observed,reference in ((graph,expected[0][sl]),(scores,expected[1][sl])):
                    np.testing.assert_allclose(observed,reference,rtol=2e-4,atol=1e-3)
                graph_errors.append(np.abs(graph-expected[0][sl]))
                score_errors.append(np.abs(scores-expected[1][sl]))
                losses.append(float(loss))
            np.testing.assert_allclose(np.mean(losses),expected[2],rtol=2e-4,atol=1e-3)
    return dict(rows=[r["row"] for r in rows],scores=sum(r["count"] for r in rows),
                max_abs_graph_score=max(float(v.max()) for v in graph_errors),
                max_abs_joint_score=max(float(v.max()) for v in score_errors),
                mean_loss_native=float(np.mean(losses)),mean_loss_batched=float(expected[2]))


def precalculated_feeds(model, cache, batches_):
    with ThreadPoolExecutor(max_workers=1) as worker:
        iterator=iter(batches_)
        batch=next(iterator,None)
        future=worker.submit(model.feed,cache,batch) if batch else None
        while batch:
            feed=future.result()
            following=next(iterator,None)
            future=worker.submit(model.feed,cache,following) if following else None
            yield batch,feed
            batch=following


def cache_locally(source, folder, rows):
    folder.mkdir()
    wanted={r["key"]+".npz" for r in rows}
    with tarfile.open(source/"graphs.tar","r|") as archive:
        for entry in archive:
            if not entry.isfile() or entry.name not in wanted:
                raise ValueError("Unexpected graph archive member")
            wanted.remove(entry.name)
            with (folder/entry.name).open("wb") as dest:
                shutil.copyfileobj(archive.extractfile(entry),dest)
    if wanted:
        raise ValueError("Incomplete graph archive")


def infer(session, model, cache, rows, args):
    scores_by_row={}
    for batch,feed in precalculated_feeds(model,cache,batches(rows,args.batch,args.atom_limit)):
        graph,scores=session.run((model.graph_score,model.score),feed)
        if not all(np.all(np.isfinite(arr)) for arr in (graph,scores)):
            raise ValueError("Nonfinite RankDiff inference")
        offset=0
        for r in batch:
            end=offset+r["count"]
            scores_by_row[r["row"]]=(graph[offset:end],scores[offset:end])
            offset=end
    stacked=[scores_by_row.pop(r["row"]) for r in rows]
    tmp=args.out/"validation_scores.tmp"
    with tmp.open("wb") as dest:
        np.savez(dest,graph=np.concatenate([s[0] for s in stacked]),
                 score=np.concatenate([s[1] for s in stacked]),count=[r["count"] for r in rows],
                 manifest_sha256=digest(args.eval_cache/"manifest.json"))
    tmp.replace(args.out/"validation_scores.npz")


def export_predictions(args):
    rows=read(args.eval_cache/"manifest.json")["rows"]
    tmp=args.out/"validation.tmp"
    with np.load(args.out/"validation_scores.npz",allow_pickle=False) as f, tmp.open("w") as dest:
        if f["manifest_sha256"].item()!=digest(args.eval_cache/"manifest.json"):
            raise ValueError("Validation score/cache mismatch")
        graph,scores,count=f["graph"],f["score"],f["count"]
        np.testing.assert_array_equal(count,[r["count"] for r in rows])
        assert count.sum()==len(graph)==len(scores)
        offset=0
        for r in rows:
            detail=read(args.eval_cache/(r["key"]+".json"))
            del detail["summary"]
            candidates=detail["candidates"]
            order=np.argsort(-scores[offset:offset+len(candidates)],kind="stable")
            for rank,i in enumerate(order,1):
                x=candidates[i]
                x.update(rank=rank,graph_score=float(graph[offset+i]),score=float(scores[offset+i]))
                if np.float32(x["graph_score"])+np.float32(x["prior"])!=np.float32(x["score"]):
                    raise ValueError("RankDiff score disagrees with graph + prior")
                if x["product"] == detail["direct"]["product"]:
                    detail["direct"]=dict(x,error=None)
            detail["candidates"]=[candidates[i] for i in order]
            dest.write(json.dumps(detail,separators=(",",":"))+"\n")
            offset+=len(candidates)
    tmp.replace(args.out/"validation.jsonl")
    metrics=evaluate(args.out/"validation.jsonl",args.eval_labels)
    metrics.update(validation_labels_sha256=digest(args.eval_labels),budget=read(args.eval_cache/"spec.json")["budget"])
    save(args.out/"validation.json",metrics)
    print(json.dumps(metrics),flush=True)


def evaluate(predictions,labels):
    stats=Counter({key:0 for key in ("rows","direct_valid","direct_product","reachable","top1","top3","top10",
                                      "prior_top1","prior_top3","prior_top10")})
    with predictions.open() as pf, labels.open() as lf:
        for pred,gold in zip_longest(pf,lf):
            if pred is None or gold is None:
                raise ValueError("Evaluation length mismatch")
            row=json.loads(pred)
            r,_,p=gold.split()[0].split(">")
            if r!=row["reactant"]:
                raise ValueError("Evaluation reactant mismatch")
            target=identity(p)
            items=row["candidates"]
            if len(set(c["product"] for c in items))!=len(items):
                raise ValueError("Duplicate candidate identities")
            rank=next((i for i,c in enumerate(items,1) if c["product"]==target),None)
            # Resolve tied prior scores conservatively, independent of RankDiff.
            prior_position=None
            if rank is not None:
                s=items[rank-1]["prior"]
                prior_position=1+sum(c["prior"]>=s and c["product"]!=target for c in items)
            stats.update(rows=1,direct_valid=int(row["direct"]["product"] is not None),
                         direct_product=int(row["direct"]["product"]==target),
                         reachable=int(rank is not None),candidates=len(items),
                         attempted=row["attempted"],invalid=row["invalid"])
            for k in (1,3,10):
                stats[f"top{k}"]+=int(rank is not None and rank<=k)
                stats[f"prior_top{k}"]+=int(prior_position is not None and prior_position<=k)
    return dict(stats)


def fit(args):
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    tf.set_random_seed(args.seed)
    train, val = (read(p/"manifest.json") for p in (args.train_cache,args.eval_cache))
    if train["spec"]["labels_sha256"] is None or val["spec"]["labels_sha256"] is not None:
        raise ValueError("Train cache needs supervised labels; inference requires unlabeled native pools")
    if train["spec"]["lambda_q"]!=1 or val["spec"]["lambda_q"]!=1:
        raise ValueError("Unexpected prior weights")
    model=BatchedRankDiff(tf,args.hidden,args.depth,args.lr)
    trainable={v.name:v.shape.as_list() for v in tf.trainable_variables()}
    params=sum(int(np.prod(s)) for s in trainable.values())
    args.out.mkdir(parents=True,exist_ok=True)
    spec=dict(hidden=args.hidden,depth=args.depth,learning_rate=args.lr,seed=args.seed,
              batch=args.batch,atom_limit=args.atom_limit,epochs=args.epochs,lambda_q=1.,
              train_manifest=digest(args.train_cache/"manifest.json"),
              eval_manifest=digest(args.eval_cache/"manifest.json"),parameters=params,budget=train["spec"]["budget"])
    specfile=args.out/"fit_settings.json"
    if specfile.exists() and read(specfile)!=spec:
        raise ValueError("Fit output already contains a different experiment")
    save(specfile,spec)
    history=[]
    with TemporaryDirectory(dir=args.scratch) as local:
        tr,ev=(Path(local)/k for k in ("train","val"))
        cache_locally(args.train_cache,tr,train["rows"])
        cache_locally(args.eval_cache,ev,val["rows"])
        with tf.Session(config=tf_config(tf)) as session:
            if not tf.config.list_physical_devices("GPU") and not args.allow_cpu:
                raise RuntimeError("Requested RankDiff GPU experiment has no visible GPU")
            state=args.out/"state.json"
            if state.exists():
                history=read(state)["history"]
                model.saver.restore(session,str(args.out/history[-1]["checkpoint"]))
            else:
                session.run(tf.global_variables_initializer())
            for epoch in range(len(history)+1,args.epochs+1):
                groups=batches(train["rows"],args.batch,args.atom_limit,args.seed+epoch)
                held=0
                loss_sum=norm_sum=0.
                ts=monotonic()
                utc=stamp()
                print("rank epoch",epoch,"start",utc,flush=True)
                for step,(batch,feed) in enumerate(precalculated_feeds(model,tr,groups),1):
                    _,loss,norm=session.run((model.step,model.loss,model.gradient_norm),feed)
                    if not np.isfinite(loss) or not np.isfinite(norm):
                        raise FloatingPointError(f"Invalid optimizer state epoch {epoch} batch {step}")
                    held+=len(batch)
                    loss_sum+=float(loss)*len(batch)
                    norm_sum+=float(norm)
                    if step%25==0 or step==len(groups):
                        print(f"rank epoch={epoch} batch={step}/{len(groups)} rows={held} loss={loss_sum/held:.5f}",flush=True)
                elapsed=monotonic()-ts
                end=stamp()
                if held!=len(train["rows"]):
                    raise ValueError("Batch traversal missed training rows")
                prefix=model.saver.save(session,str(args.out/"model"),global_step=epoch)
                history.append(dict(epoch=epoch,rows=held,updates=len(groups),seconds=elapsed,
                                    started_utc=utc,ended_utc=end,loss=loss_sum/held,
                                    mean_gradient_norm=norm_sum/len(groups),rows_per_second=held/elapsed,
                                    checkpoint=Path(prefix).name))
                save(state,dict(history=history))
                save(Path(prefix+".train.json"),spec)
            prefix=args.out/history[-1]["checkpoint"]
            batch=next((b for b in batches(train["rows"],max(2,args.batch),args.atom_limit) if len(b)>=2),None)
            if batch is None:
                batch=[train["rows"][0]]
            testfeed=model.feed(tr,batch)
            before=session.run([model.graph_score,model.score,model.loss],testfeed)
            model.saver.restore(session,str(prefix))
            after=session.run([model.graph_score,model.score,model.loss],testfeed)
            for fresh,restored in zip(before,after):
                np.testing.assert_allclose(restored,fresh,atol=1e-5,rtol=1e-6)
            start=stamp()
            infer(session, model, ev,val["rows"],args)
            end=stamp()
        parity=equivalence(tf,prefix,tr,batch,after,args)
    result=dict(**spec,history=history,checkpoint=str(prefix),training_started_utc=history[0]["started_utc"],
                training_ended_utc=history[-1]["ended_utc"],val_scoring_started_utc=start,val_scoring_ended_utc=end,
                trainable_shapes=trainable,checkpoint_native_parity=parity,
                train_gold_injected=train["gold_injected"],train_rows=train["count"],eval_rows=val["count"])
    save(args.out/"training.json",result)
    print("rank verified",params,"trainable parameters; native parity",parity,flush=True)
    if not args.defer_evaluation:
        export_predictions(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="cmd",required=True)
    prep=subs.add_parser("prepare")
    prep.add_argument("--proposals",required=True,type=Path)
    prep.add_argument("--labels",type=Path,help="Training only. Omit entirely for evaluation cache.")
    prep.add_argument("--out",required=True,type=Path)
    prep.add_argument("--budget",type=int,default=150)
    prep.add_argument("--workers",type=int,default=8)
    train=subs.add_parser("fit")
    score=subs.add_parser("evaluate")
    for cmd in train,score:
        cmd.add_argument("--eval-cache",required=True,type=Path)
        cmd.add_argument("--eval-labels",type=Path,required=cmd is score)
        cmd.add_argument("--out",required=True,type=Path)
    train.add_argument("--train-cache",required=True,type=Path)
    train.add_argument("--hidden",type=int,default=500)
    train.add_argument("--depth",type=int,default=3)
    train.add_argument("--batch",type=int,default=4)
    train.add_argument("--atom-limit",type=int,default=12000,help="Maximum graph*atom positions per batch, except a single larger reaction")
    train.add_argument("--epochs",type=int,default=4)
    train.add_argument("--lr",type=float,default=.001)
    train.add_argument("--seed",type=int,default=2026)
    train.add_argument("--scratch",type=Path,help="Local CPU scratch for unarchived arrays (default TMPDIR)")
    train.add_argument("--allow-cpu",action="store_true",help="Permit a CPU-only compatibility test")
    train.add_argument("--defer-evaluation",action="store_true")
    args=parser.parse_args()
    if args.cmd=="prepare" and (args.workers<1 or args.budget<3):
        parser.error("Require workers>=1 and budget>=3")
    if args.cmd=="fit" and (min(args.batch,args.epochs,args.depth,args.hidden,args.atom_limit)<1 or args.lr<=0 or
                            (not args.defer_evaluation and not args.eval_labels)):
        parser.error("Invalid fit geometry/rate, or missing --eval-labels without --defer-evaluation")
    {"prepare":prepare,"fit":fit,"evaluate":export_predictions}[args.cmd](args)


if __name__=="__main__":
    main()
