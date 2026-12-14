"""Fit the validation-selected Core's Ranker with four reactions per Adam update."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import signal
import threading
import time

import numpy as np
import tensorflow.compat.v1 as tf

from . import full_rank_data as data
from .full_rank_train import Run, feed_groups, logsumexp, read, shard_sequence, slice_graphs, validation_counts
from .ranker_dual_speed.bench import Parallel

EFFECTIVE_BATCH = 4
FORMAL_EPOCHS = 3
DECAY_FACTOR = .9
DECAY_STEPS = 35000
PROTOCOL = "full_validation_core_batch4_stepdecay_v2"


def step_rate(updates, decay_steps=DECAY_STEPS, decay_factor=DECAY_FACTOR):
    return .001 * decay_factor**(updates // decay_steps)


def physical_batches(rows, pending, atom_limit):
    """Fuse an aligned four-row Adam batch only if each whole pool fits one card."""
    i = 0
    while i < len(rows):
        group = rows[i:i+EFFECTIVE_BATCH]
        if (pending+i) % EFFECTIVE_BATCH == 0 and len(group) == EFFECTIVE_BATCH and all(
                (r['count']+1)*r['atoms'] <= atom_limit for r in group):
            yield group
            i += EFFECTIVE_BATCH
        else:
            yield rows[i:i+1]
            i += 1


def tower_batch(graph, arrays, rows):
    counts = [len(a[-1]) for a in arrays]
    if len(rows) != len(graph.towers) or counts != [r['count'] for r in rows]:
        raise ValueError("Incomplete reaction-parallel batch")
    if any(not isinstance(r['target'], (int,np.integer)) or not 0 <= r['target'] < n
           for r,n in zip(rows,counts)):
        raise ValueError("Invalid supervised target")
    offsets = np.cumsum([0]+counts[:-1])
    feed = {graph.order:np.arange(sum(counts)), graph.groups:np.repeat(np.arange(len(rows)),counts),
            graph.targets:offsets+[r['target'] for r in rows]}
    for tower,a in zip(graph.towers, arrays):
        feed.update(feed_groups(tower,[a]))
    return feed


def prefetch(api, cache, split, shard, groups, graph, atom_limit):
    """One read-only connection per worker; output follows the saved row order."""
    local = threading.local()

    def load(rows):
        if not hasattr(local, "conn"):
            local.conn = api.connect_ro(api.shard_path(cache, split, shard))
        if split == 'train' and len(rows) > 1:
            arrays = [api.load_row_graphs(local.conn,r) for r in rows]
            return rows, None, tower_batch(graph, arrays, rows)
        row = rows[0]
        arrays = api.load_row_graphs(local.conn, row)
        if len(arrays[-1]) != row['count'] or not row['count']:
            raise ValueError("Cache row and candidate count disagree")
        capacity = max(1, atom_limit // row['atoms'] - 1) * len(graph.towers)
        if row['count'] <= capacity:
            target = row['target'] if split == 'train' else 0
            if not isinstance(target, (int,np.integer)) or not 0 <= target < row['count']:
                raise ValueError("Invalid supervised target")
            return rows, None, graph.feed([arrays], [dict(row,target=target)])
        return rows, arrays, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        for group in groups:
            pending.append(pool.submit(load, group))
            if len(pending) == 6:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def reaction(graph, session, arrays, row, atom_limit, training):
    """Accumulate the sum gradient for exactly one full-pool CE, or return its logits."""
    n = len(arrays[-1])
    if row['count'] != n or not n:
        raise ValueError("Cache row and candidate count disagree")
    width = max(1, atom_limit // row["atoms"] - 1) * len(graph.towers)
    target = row["target"] if training else 0
    if not isinstance(target, (int,np.integer)) or not 0 <= target < n:
        raise ValueError("Missing target for supervised row")
    if n <= width:
        feed = graph.feed([arrays], [dict(row,target=target)])
        if training:
            _, loss = session.run((graph.add_row, graph.loss), feed)
            return float(loss)
        return session.run(graph.scores, feed)

    # One global denominator across all towers AND all tiles of this reaction.
    def tiled_feeds():
        for i in range(0, n, width):
            j = min(i+width,n)
            yield slice(i,j), graph.feed([slice_graphs(arrays,i,j)], [dict(row,target=0)])

    scores = np.empty(n, np.float32)
    for span, feed in tiled_feeds():
        scores[span] = session.run(graph.scores, feed)
    if not training:
        return scores
    log_z = logsumexp(scores)
    coeff = np.exp(scores.astype(np.float64)-log_z).astype(np.float32)
    coeff[target] -= 1.
    for span, feed in tiled_feeds():
        feed[graph.score_derivative] = coeff[span]
        session.run(graph.add_row, feed)
    return float(log_z-scores[target])


def record_validation(agg, scores, rows):
    agg.update(validation_counts(scores,rows))
    spread = float(np.max(scores)) - float(np.min(scores))
    agg['max_logit_spread'] = max(agg['max_logit_spread'],spread)
    hits = [r['target'] for r in rows if r['target'] is not None]
    if hits:
        worst = logsumexp(scores) - float(np.min(scores[hits]))
        agg['max_conditional_row_ce'] = max(agg['max_conditional_row_ce'],worst)


class FormalRun(Run):
    def __init__(self, args, api, selection):
        if not (args.out/'settings.json').exists() and set(args.out.iterdir()) - {args.out/'trainer.lock'}:
            raise ValueError("Fresh formal runs require an empty output directory")
        self.decay_steps = getattr(args, "decay_steps", DECAY_STEPS)
        super().__init__(args,api,dict(protocol=PROTOCOL,
                         effective_batch=EFFECTIVE_BATCH, cursor_unit="ordered_row_or_validation_query",
                         learning_rate_decay_factor=DECAY_FACTOR, learning_rate_decay_steps=self.decay_steps,
                         core_epoch=selection['epoch'], core_step=selection['step'],
                         selection="max validation query_top1, min conditional_ce, earliest epoch"))
        self.pending_rows = 0

    @staticmethod
    def selection_key(report):
        v=report['validation']
        return (-v['query_top1'], v['conditional_ce'] if v['conditional_ce'] is not None else float('inf'),
                report['epoch'])

    def persist(self, graph, session):
        # Uncommitted changes only live in RAM. A crash replays from the last
        # saved weight/cursor pair; it never skips partially accumulated rows.
        if self.pending_rows == 0:
            super().persist(graph, session)

    def process_shard(self, graph, session, split, shard, final_shard):
        s, training = self.state, split=="train"
        with self.api.open_shard(self.args.cache,split,shard) as conn:
            rows = self.api.shard_rows(conn)
        if training:
            rng = np.random.default_rng(np.random.SeedSequence([self.args.seed,s["epoch"],shard]))
            rng.shuffle(rows)
            work = [[r] for r in rows]
        else:
            queries = defaultdict(list)
            for r in rows:
                if r["injected"]:
                    raise ValueError("Validation candidates must be natural")
                queries[r["query"]].append(r)
            work = list(queries.values())
        pos = s["batch_position"]
        if not 0 <= pos <= len(work):
            raise ValueError("Invalid resume cursor")
        agg = Counter(s['totals'])
        groups = work[pos:]
        if training and len(graph.towers) == EFFECTIVE_BATCH:
            groups = physical_batches(rows[pos:], self.pending_rows, self.args.atom_limit)
        stream = prefetch(self.api,self.args.cache,split,shard,groups,graph,self.args.atom_limit)
        try:
            i = pos
            for group,arrays,feed in stream:
                i += len(group) if training else 1
                if feed is None:
                    result = reaction(graph,session,arrays,group[0],self.args.atom_limit,training)
                elif training:
                    _, result = session.run((graph.add_row,graph.loss),feed)
                    result = float(result)
                else:
                    result = session.run(graph.scores,feed)
                if not np.isfinite(result).all():
                    raise FloatingPointError("Nonfinite full-pool scores or loss")
                if training:
                    agg.update(rows=len(group), ce_sum=result*len(group), injected=sum(int(r['injected']) for r in group))
                    self.pending_rows += len(group)
                    if self.pending_rows == EFFECTIVE_BATCH or (final_shard and i==len(work)):
                        lr = step_rate(s['updates'], self.decay_steps)
                        # A fused four-tower loss is already the mean over the four reactions.
                        divisor = 1 if len(group) == EFFECTIVE_BATCH else self.pending_rows
                        session.run(graph.step,{graph.learning_rate:lr,graph.divisor:divisor})
                        agg.update(updates=1)
                        s['updates'] += 1
                        self.pending_rows = 0
                        agg['learning_rate'] = lr
                else:
                    record_validation(agg,result,group)
                s.update(batch_position=i,totals=dict(agg))
                if self.pending_rows:
                    continue
                if (training and s['updates']==1 or time.monotonic()-self.last_saved>=self.args.checkpoint_seconds
                        or s['updates']-self.last_saved_updates>=self.args.checkpoint_updates):
                    self.persist(graph,session)
                    self.progress("running",shard=shard)
                if self.timed_out() or (self.args.max_updates and s['updates']-self.start_updates>=self.args.max_updates):
                    self.persist(graph,session)
                    self.progress("yielded",shard=shard)
                    return False
        finally:
            stream.close()
        return True

    def train(self):
        s = self.state
        if s['complete']:
            return
        tf.set_random_seed(self.args.seed)
        if not self.args.allow_cpu and len(tf.config.list_physical_devices('GPU'))!=self.args.gpus:
            raise RuntimeError("Visible GPU count differs from --gpus")
        graph = Parallel(self.args.gpus,accumulate_rows=True)
        graph.parameters = sum(int(np.prod(v.shape.as_list())) for v in graph.weights.values())
        if graph.parameters!=1802501:
            raise ValueError("Unexpected parameter count")
        graph.saver = graph.restore
        cfg = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=2, inter_op_parallelism_threads=2)
        cfg.gpu_options.allow_growth = True
        with tf.Session(config=cfg) as session:
            session.run(tf.global_variables_initializer())
            if s['checkpoint']:
                graph.saver.restore(session,str(self.args.out/s['checkpoint']))
            session.run(graph.sync)
            self.persist(graph,session)
            while not s['complete']:
                split = s['split']
                order = shard_sequence(split,s['epoch'],self.manifest['splits'][split]['shards'],self.args.seed)
                if s['shard_position']==len(order):
                    if self.pending_rows:
                        # A data index can have empty trailing hash shards.
                        lr = step_rate(s['updates'], self.decay_steps)
                        session.run(graph.step,{graph.learning_rate:lr,graph.divisor:self.pending_rows})
                        s['updates'] += 1
                        s['totals']['updates'] = s['totals'].get('updates',0)+1
                        s['totals']['learning_rate'] = lr
                        self.pending_rows = 0
                    self.finalize_split(graph,session)
                    continue
                shard = int(order[s['shard_position']])
                if not self.wait(split,shard):
                    self.persist(graph,session)
                    if self.pending_rows:
                        self.state = read(self.path)
                    self.progress("waiting_for_shard",shard=shard)
                    return
                if not self.process_shard(graph,session,split,shard,s['shard_position']==len(order)-1):
                    return
                s.update(shard_position=s['shard_position']+1,batch_position=0)
                self.persist(graph,session)
            self.progress("complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--gpus",type=int,choices=(1,4),default=4)
    p.add_argument("--epochs",type=int,default=FORMAL_EPOCHS)
    p.add_argument("--decay-steps",type=int,default=DECAY_STEPS)
    p.add_argument("--atom-limit",type=int,default=24000)
    p.add_argument("--checkpoint-updates",type=int,default=128)
    p.add_argument("--checkpoint-seconds",type=float,default=120.)
    p.add_argument("--wait-seconds",type=float,default=50.)
    p.add_argument("--max-updates",type=int,default=0)
    args = p.parse_args()
    if min(args.epochs,args.decay_steps,args.atom_limit,args.checkpoint_updates,args.checkpoint_seconds)<1 or min(args.wait_seconds,args.max_updates)<0:
        p.error("Invalid run bounds")
    from .formal_core import verify_training_cache
    selected = verify_training_cache(args.cache,args.seed)
    args.batch = EFFECTIVE_BATCH
    args.max_seconds = 0.
    args.allow_cpu = False
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'trainer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = FormalRun(args,data,selected)
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_:setattr(run,'stop',True))
        run.train()
        if not run.state['complete']:
            raise SystemExit(75)


if __name__=='__main__':
    main()
