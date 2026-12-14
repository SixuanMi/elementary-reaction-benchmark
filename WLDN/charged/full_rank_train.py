"""Stream full-budget candidate shards through the 500-dimensional Coley RankDiff."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from .medium_rank_graph import BatchedRankDiff, batches


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def logsumexp(scores):
    largest = float(np.max(scores))
    return largest + np.log(np.exp(scores.astype(np.float64) - largest).sum())


def slice_graphs(arrays, start, end):
    ids = np.r_[0, np.arange(start + 1, end + 1)]
    return (*[a[ids] for a in arrays[:-1]], arrays[-1][start:end])


def feed_groups(model, records, targets=None):
    """Rebase neighboring graph indices, with one distinct reactant per candidate set."""
    atoms = np.concatenate([a[0] for a in records])
    degree = np.concatenate([a[4] for a in records])
    prior = np.concatenate([a[5] for a in records])
    g, n, _ = atoms.shape
    nb = records[0][2].shape[-1]
    bond = np.zeros((g, max(a[1].shape[1] for a in records), records[0][1].shape[-1]), np.float32)
    nei = np.empty((g, n, nb, 2), np.int32)
    edge = np.empty_like(nei)
    center = np.empty(g, np.int32)
    candidates, groups, global_gold = [], [], []
    first = 0
    for idx, (at, bo, neighbor, edges, deg, p) in enumerate(records):
        end = first + len(at)
        if at.shape[1] != n or len(at) != len(p) + 1 or len(p) < 1:
            raise ValueError("Inconsistent candidate layout")
        bond[first:end, :bo.shape[1]] = bo
        nei[first:end,:,:,0] = edge[first:end,:,:,0] = np.arange(first,end)[:,None,None]
        nei[first:end,:,:,1] = neighbor
        edge[first:end,:,:,1] = edges
        center[first:end] = first
        if targets is not None:
            tgt = targets[idx]
            if not isinstance(tgt, (int, np.integer)) or not 0 <= tgt < len(p):
                raise ValueError("Invalid supervised candidate index")
            global_gold.append(len(candidates) + tgt)
        candidates.extend(range(first + 1, end))
        groups.extend([idx] * len(p))
        first = end
    feed = dict(zip(model.inputs, (atoms, bond, nei, edge, degree)))
    feed.update({model.centers: center, model.candidates: candidates, model.prior: prior, model.group: groups})
    if targets is not None:
        feed[model.targets] = global_gold
    return feed


class TrainingGraph:
    def __init__(self, tf):
        self.model = model = BatchedRankDiff(tf, 500, 3, .001)
        variables = tf.trainable_variables()
        self.parameters = sum(int(np.prod(v.shape.as_list())) for v in variables)
        if self.parameters != 1802501:
            raise ValueError(f"Unexpected parameter count {self.parameters}")

        # Both update paths share one Adam instance and one pair of slots per
        # parameter. A large pool gets one update AFTER its full CE gradient.
        opt = tf.train.AdamOptimizer(.001, name="full_adam")
        grad = tf.gradients(model.loss, variables)
        with tf.variable_scope("partial_gradients"):
            acc = [tf.get_variable(f"v{i}", initializer=tf.zeros_like(v.initial_value),
                                   trainable=False, collections=[tf.GraphKeys.LOCAL_VARIABLES])
                   for i,v in enumerate(variables)]
        self.clear = tf.group(*(x.assign(tf.zeros_like(x)) for x in acc))
        self.coeff = tf.placeholder(tf.float32, [None], name="complete_pool_dloss_ds")
        contribution = tf.gradients(model.score, variables, grad_ys=self.coeff)
        self.accumulate = tf.group(*(x.assign_add(g) for x,g in zip(acc,contribution)))

        def update(gradients):
            clipped, norm = tf.clip_by_global_norm(gradients, 50.)
            with tf.control_dependencies([tf.check_numerics(norm, "Nonfinite RankDiff gradient")]):
                op = opt.apply_gradients(zip(clipped, variables))
            return op, norm

        self.full_step, self.full_norm = update(grad)
        self.chunk_step, self.chunk_norm = update(acc)
        # Publish the active optimizer state under the names read by the native
        # RankDiff saver. The unused optimizer built by BatchedRankDiff is omitted.
        mapping = {v.op.name:v for v in variables}
        for v in variables:
            mapping[v.op.name + "/Adam"] = opt.get_slot(v, "m")
            mapping[v.op.name + "/Adam_1"] = opt.get_slot(v, "v")
        powers = [x for x in opt.variables() if x.op.name.split("/")[-1].startswith(("beta1_power","beta2_power"))]
        for prefix in ("beta1_power","beta2_power"):
            mapping[prefix], = [x for x in powers if x.op.name.split("/")[-1].startswith(prefix)]
        self.saver = tf.train.Saver(var_list=mapping, max_to_keep=0, save_relative_paths=True)

    @staticmethod
    def spans(arrays, atom_limit):
        n = arrays[0].shape[1]
        width = max(1, atom_limit // n - 1)
        count = len(arrays[-1])
        return [(i,min(i+width,count)) for i in range(0,count,width)]

    def score(self, session, arrays, spans):
        parts = []
        for start,end in spans:
            feed = feed_groups(self.model,[slice_graphs(arrays,start,end)])
            parts.append(session.run(self.model.score,feed))
        scores = np.concatenate(parts)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite candidate score")
        return scores

    def train_batch(self, session, arrays, rows, atom_limit):
        targets = [r["target"] for r in rows]
        if len(rows)>1 or (len(arrays[0][5])+1)*rows[0]["atoms"]<=atom_limit:
            feed = feed_groups(self.model, arrays, targets)
            _,loss,norm = session.run((self.full_step,self.model.loss,self.full_norm),feed)
            return float(loss), float(norm), False
        data, = arrays
        spans = self.spans(data,atom_limit)
        scores = self.score(session,data,spans)
        target, = targets
        if target is None or not 0 <= target < len(scores):
            raise ValueError("Missing large-pool supervised target")
        log_z = logsumexp(scores)
        weights = np.exp(scores.astype(np.float64)-log_z).astype(np.float32)
        weights[target] -= 1.
        session.run(self.clear)
        for start,end in spans:
            feed = feed_groups(self.model,[slice_graphs(data,start,end)])
            feed[self.coeff] = weights[start:end]
            session.run(self.accumulate,feed)
        _,norm = session.run((self.chunk_step,self.chunk_norm))
        return float(log_z-scores[target]),float(norm),True


def validation_counts(scores, rows):
    order = np.argsort(-scores,kind="stable")
    positions = np.empty_like(order)
    positions[order] = np.arange(1,len(order)+1)
    log_z = logsumexp(scores)
    agg = Counter(rows=len(rows),queries=1,covered=0,top1=0,top3=0,top10=0,top128=0,
                  query_covered=0,query_top1=0,query_top3=0,query_top10=0,query_top128=0,ce_sum=0.)
    best = len(scores)+1
    for r in rows:
        t = r["target"]
        if t is None:
            continue
        if r["injected"] or not 0 <= t < len(scores):
            raise ValueError("Evaluation requires a target in the natural candidate pool")
        rank = int(positions[t])
        agg["covered"] += 1
        agg["ce_sum"] += float(log_z - scores[t])
        best = min(rank,best)
        for k in (1,3,10,128):
            agg[f"top{k}"] += int(rank<=k)
    agg["query_covered"] = int(agg["covered"]>0)
    for k in (1,3,10,128):
        agg[f"query_top{k}"] = int(agg["covered"]>0 and best<=k)
    return agg


def metric(agg, numerator, denominator):
    return agg[numerator]/agg[denominator] if agg[denominator] else None


def shard_sequence(split, epoch, count, seed):
    order = np.arange(count)
    if split=="train" and epoch>1:
        np.random.default_rng(seed+epoch).shuffle(order)
    return order


class Run:
    def __init__(self,args, cache_api, extra_settings=None):
        self.args = args
        self.api = cache_api
        self.stop = False
        self.started = self.last_saved = time.monotonic()
        self.start_updates = self.last_saved_updates = 0
        self.manifest = read(args.cache/"manifest.json")
        manifest_hash = hashlib.sha256((args.cache/"manifest.json").read_bytes()).hexdigest()
        expected = (100,1500,18000,1.)
        policy = tuple(self.manifest.get(k) for k in ("per_size","budget","attempt_limit","lambda_q"))
        if policy!=expected:
            raise ValueError(f"Expected full-budget candidate policy {expected}, got {policy}")
        search_hash = hashlib.sha256((args.cache/"search.json").read_bytes()).hexdigest()
        self.settings = dict(cache_manifest_sha256=manifest_hash, search_sha256=search_hash,
                             budget=1500,per_size=100,attempt_limit=18000,batch=args.batch,atom_limit=args.atom_limit,
                             hidden=500,depth=3,seed=args.seed,epochs=args.epochs,learning_rate=.001,
                             gradient_clip_norm=50.,lambda_q=1.,optimizer="Adam")
        self.settings.update(extra_settings or {})
        settings = args.out/"settings.json"
        if settings.exists() and read(settings)!=self.settings:
            raise ValueError("Output already bound to a different cache or training configuration")
        save(settings,self.settings)
        self.path = args.out/"state.json"
        self.state = read(self.path) if self.path.exists() else {
            "epoch":1,"split":"train","shard_position":0,"batch_position":0,"updates":0,
            "totals":{},"checkpoint":None,"history":[],"best":None,"complete":False}
        self.start_updates = self.last_saved_updates = self.state["updates"]

    def timed_out(self):
        return self.stop or (self.args.max_seconds and time.monotonic()-self.started>=self.args.max_seconds)

    def progress(self,status,**extra):
        s = self.state
        info = dict(timestamp_utc=now(),status=status,epoch=s["epoch"],split=s["split"],
                    shard_position=s["shard_position"],batch_position=s["batch_position"],
                    updates=s["updates"],totals=s["totals"],checkpoint=s["checkpoint"],**extra)
        save(self.args.out/"progress.json",info)
        print(json.dumps(info,separators=(",",":")),flush=True)

    def persist(self, graph, session):
        s = self.state
        # Write weights into the inactive slot before atomically committing the
        # cursor. An interrupted write always leaves the previous slot intact.
        if not s["checkpoint"] or self.last_saved_updates!=s["updates"]:
            dest = "latest-b/model" if s["checkpoint"]=="latest-a/model" else "latest-a/model"
            prefix = self.args.out/dest
            prefix.parent.mkdir(exist_ok=True)
            graph.saver.save(session,str(prefix),write_state=False,write_meta_graph=False)
            s["checkpoint"] = dest
        save(self.path,s)
        self.last_saved = time.monotonic()
        self.last_saved_updates = s["updates"]

    def wait(self,split,shard):
        start = time.monotonic()
        while not (self.args.cache/split/f"part-{shard:05d}.sqlite").is_file():
            if self.timed_out() or time.monotonic()-start>=self.args.wait_seconds:
                return False
            time.sleep(min(5.,max(.1,self.args.wait_seconds-(time.monotonic()-start))))
        return True

    def finalize_split(self, graph, session):
        s = self.state
        split = s["split"]
        totals = s["totals"]
        required = self.manifest["splits"][split]["rows"]
        if totals.get("rows",0)!=required:
            raise RuntimeError(f"Epoch {s['epoch']} processed {totals.get('rows')} of {required} {split} records")
        if split=="train":
            prefix = self.args.out/"epochs"/f"{s['epoch']:02d}"/"model"
            prefix.parent.mkdir(parents=True,exist_ok=True)
            graph.saver.save(session,str(prefix),write_state=False,write_meta_graph=False)
            save(Path(str(prefix)+".train.json"),dict(self.settings,parameters=graph.parameters))
            s["train_epoch"] = dict(totals,mean_ce=metric(totals,"ce_sum","rows"))
            s["split"] = "val"
        else:
            report = dict(epoch=s["epoch"],updates=s["updates"],train=s.pop("train_epoch"),
                          validation=dict(totals,top1_accuracy=metric(totals,"top1","rows"),
                                          natural_coverage=metric(totals,"covered","rows"),
                                          conditional_ce=metric(totals,"ce_sum","covered")),
                          checkpoint=f"epochs/{s['epoch']:02d}/model")
            save(self.args.out/"epochs"/f"{s['epoch']:02d}"/"metrics.json",report)
            s["history"].append(report)
            if s["best"] is None or self.selection_key(report)<self.selection_key(s["best"]):
                s["best"] = report
                save(self.args.out/"best.json",report)
            s["complete"] = s["epoch"]==self.args.epochs
            if not s["complete"]:
                s["epoch"]+=1
                s["split"]="train"
        s.update(shard_position=0,batch_position=0,totals={})
        self.persist(graph,session)

    @staticmethod
    def selection_key(report):
        return (-report["validation"]["top1"], report["epoch"])

    def process(self,graph,session,conn,split,shard):
        s = self.state
        rows = self.api.shard_rows(conn)
        agg = Counter(s["totals"])
        if split=="train":
            seed = np.random.SeedSequence([self.args.seed,s["epoch"],shard])
            work = batches(rows,self.args.batch,self.args.atom_limit,seed)
        else:
            by_query = defaultdict(list)
            for r in rows:
                if r["injected"]:
                    raise ValueError("Validation row contains an injected candidate")
                by_query[r["query"]].append(r)
            work = list(by_query.values())
        if not 0 <= s["batch_position"] <= len(work):
            raise ValueError("Checkpoint cursor outside current shard")
        for i in range(s["batch_position"],len(work)):
            group = work[i]
            if split=="train":
                arrays = [self.api.load_row_graphs(conn,r) for r in group]
                loss,norm,chunked = graph.train_batch(session,arrays,group,self.args.atom_limit)
                if not np.isfinite([loss,norm]).all():
                    raise FloatingPointError("Nonfinite batch loss or gradient")
                agg.update(rows=len(group),ce_sum=loss*len(group),chunked_updates=int(chunked),
                           injected=sum(r["injected"] for r in group),updates=1)
                s["updates"]+=1
            else:
                data = self.api.load_row_graphs(conn,group[0])
                scores = graph.score(session,data,graph.spans(data,self.args.atom_limit))
                agg.update(validation_counts(scores,group))
            s["batch_position"] = i+1
            s["totals"] = dict(agg)
            first_update = split=="train" and s["updates"]==1
            if (first_update or time.monotonic()-self.last_saved>=self.args.checkpoint_seconds
                    or s["updates"]-self.last_saved_updates>=self.args.checkpoint_updates):
                self.persist(graph,session)
                self.progress("running",shard=shard)
            if self.timed_out() or (self.args.max_updates and s["updates"]-self.start_updates>=self.args.max_updates):
                self.persist(graph,session)
                self.progress("yielded",shard=shard)
                return False
        return True

    def train(self):
        import tensorflow.compat.v1 as tf
        from .core import tf_session
        tf.disable_v2_behavior()
        tf.set_random_seed(self.args.seed)
        if not self.args.allow_cpu and not tf.config.list_physical_devices("GPU"):
            raise RuntimeError("RankDiff requires a GPU")
        s = self.state
        if s["complete"]:
            self.progress("complete")
            return
        graph = TrainingGraph(tf)
        with tf_session(tf) as session:
            session.run([tf.global_variables_initializer(),tf.local_variables_initializer()])
            if s["checkpoint"]:
                graph.saver.restore(session,str(self.args.out/s["checkpoint"]))
            while not s["complete"]:
                split = s["split"]
                seq = shard_sequence(split,s["epoch"],self.manifest["splits"][split]["shards"],self.args.seed)
                if s["shard_position"]==len(seq):
                    self.finalize_split(graph,session)
                    continue
                shard = int(seq[s["shard_position"]])
                if not self.wait(split,shard):
                    self.persist(graph,session)
                    self.progress("waiting_for_shard",shard=shard)
                    return
                self.progress("running",shard=shard)
                with self.api.open_shard(self.args.cache,split,shard) as conn:
                    if not self.process(graph,session,conn,split,shard):
                        return
                s.update(shard_position=s["shard_position"]+1,batch_position=0)
                self.persist(graph,session)
            self.progress("complete")


def main():
    import sys
    if "--legacy-fixed-lr" not in sys.argv:
        from .formal_rank_train import main as train_formal
        return train_formal()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-fixed-lr", action="store_true",
                        help="Reproduce the archived per-microbatch optimizer")
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--atom-limit",type=int,default=10000)
    parser.add_argument("--wait-seconds",type=float,default=180.)
    parser.add_argument("--checkpoint-updates",type=int,default=128)
    parser.add_argument("--checkpoint-seconds",type=float,default=120.)
    parser.add_argument("--max-seconds",type=float,default=0.)
    parser.add_argument("--max-updates",type=int,default=0,
                        help="Optional per-allocation update limit, zero for unlimited")
    parser.add_argument("--allow-cpu",action="store_true",help="Allow small CPU regression fixtures")
    args = parser.parse_args()
    if (min(args.epochs,args.batch,args.atom_limit,args.checkpoint_updates,args.checkpoint_seconds)<=0
            or min(args.max_seconds,args.wait_seconds,args.max_updates)<0):
        parser.error("Invalid training or scheduling bounds")
    from . import full_rank_data
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"trainer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run = Run(args,full_rank_data)
        for signum in (signal.SIGINT,signal.SIGTERM):
            signal.signal(signum,lambda *_:setattr(run,"stop",True))
        run.train()


if __name__=="__main__":
    main()
