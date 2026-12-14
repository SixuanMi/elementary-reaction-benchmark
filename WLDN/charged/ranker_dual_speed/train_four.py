"""Resume a production RankDiff cursor with the measured four-tower candidate layout."""
import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import signal
import threading
import time

from bench import Parallel, batches, cache, np, tf
from sustained import ordered_feeds
from charged.full_rank_train import Run, logsumexp, now, read, save, shard_sequence, validation_counts


class ShardLoader:
    def __init__(self, root, split, shard, graph):
        self.path = cache.shard_path(root, split, shard)
        self.validation = split == "val"
        self.graph = graph
        self.local = threading.local()

    def prepare(self, rows):
        if not hasattr(self.local, "db"):
            self.local.db = cache.connect_ro(self.path)
        if self.validation:
            # All initial labels for this query refer to one identical natural pool.
            # Parallel.feed also builds CE placeholders; evaluation fetches scores only.
            representatives = [dict(rows[0], target=0)]
        else:
            representatives = rows
        arrays = [cache.load_row_graphs(self.local.db, r) for r in representatives]
        return self.graph.feed(arrays, representatives)


def validation_groups(rows):
    by_query = defaultdict(list)
    for row in rows:
        if row["injected"]:
            raise ValueError("Injected validation candidate")
        by_query[row["query"]].append(row)
    return list(by_query.values())


def evaluate_feed(graph, session, feed, rows):
    scores = session.run(graph.scores, feed)
    if len(scores) != rows[0]["count"] or not np.isfinite(scores).all():
        raise ValueError("Incomplete or nonfinite validation scores")
    return validation_counts(scores, rows)


class FourCardRun(Run):
    def process(self, graph, session, conn, split, shard):
        s = self.state
        rows = self.api.shard_rows(conn)
        if split == "train":
            rng = np.random.SeedSequence([self.args.seed, s["epoch"], shard])
            work = batches(rows, self.args.batch, self.args.atom_limit, rng)
        else:
            work = validation_groups(rows)
        cursor = s["batch_position"]
        if not 0 <= cursor <= len(work):
            raise ValueError("Restored batch cursor outside shard")
        agg = Counter(s["totals"])
        pending = work[cursor:]
        feeds = ordered_feeds(ShardLoader(self.args.cache, split, shard, graph), pending, 6, 4, False)
        try:
            for i, (group, feed) in enumerate(zip(pending, feeds), cursor):
                first = split == "train" and s["updates"] == self.start_updates
                if split == "train":
                    options = metadata = None
                    if first:
                        score = session.run(graph.scores, feed)
                        start = 0
                        ce = []
                        for r in group:
                            end = start + r["count"]
                            ce.append(logsumexp(score[start:end]) - score[start+r["target"]])
                            start = end
                        if start != len(score):
                            raise ValueError("First resumed batch did not cover every candidate")
                        options = tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE)
                        metadata = tf.RunMetadata()
                    _, loss, norm = session.run([graph.step, graph.loss, graph.norm], feed,
                                                options=options, run_metadata=metadata)
                    if not np.isfinite([loss, norm]).all():
                        raise FloatingPointError("Nonfinite four-card optimizer update")
                    if first:
                        np.testing.assert_allclose(loss, np.mean(ce), atol=1e-4, rtol=1e-5)
                        trace = {d.device: sum("MatMul" in n.node_name and "grad" in n.node_name.lower()
                                              for n in d.node_stats) for d in metadata.step_stats.dev_stats}
                        per_device = [trace.get(f"/device:GPU:{k}/stream:all", 0) for k in range(4)]
                        if min(per_device) < 1:
                            raise RuntimeError(f"Missing four-card gradient kernels: {trace}")
                        save(self.args.out/f"first-update-{self.start_updates + 1}.json",
                             dict(restored_updates=self.start_updates, shard=shard, batch=i,
                                  rows=[r["row"] for r in group], candidates=start, loss=float(loss),
                                  independent_ce=float(np.mean(ce)), gradient_matmuls=per_device))
                    agg.update(rows=len(group), ce_sum=float(loss)*len(group), updates=1,
                               injected=sum(r["injected"] for r in group))
                    s["updates"] += 1
                else:
                    agg.update(evaluate_feed(graph, session, feed, group))
                s["totals"] = dict(agg)
                s["batch_position"] = i+1
                if (first or time.monotonic()-self.last_saved >= self.args.checkpoint_seconds
                        or s["updates"]-self.last_saved_updates >= self.args.checkpoint_updates):
                    self.persist(graph, session)
                    self.progress("running", shard=shard)
                if self.timed_out():
                    self.persist(graph, session)
                    self.progress("yielded", shard=shard)
                    return False
        finally:
            feeds.close()
        return True

    def validation_probe(self, graph, session):
        path = self.args.out/"validation-probe.json"
        shard = 0
        if path.exists() or not cache.shard_path(self.args.cache, "val", shard).exists():
            return
        with self.api.open_shard(self.args.cache, "val", shard) as conn:
            groups = validation_groups(self.api.shard_rows(conn))[:68]
        if len(groups) <= 4:
            return
        loader = ShardLoader(self.args.cache, "val", shard, graph)
        start = time.monotonic()
        for rows, feed in zip(groups[:4], ordered_feeds(loader, groups[:4], 6, 4, False)):
            evaluate_feed(graph, session, feed, rows)
        warm = time.monotonic() - start
        measured = groups[4:]
        totals = Counter()
        start = time.monotonic()
        for rows, feed in zip(measured, ordered_feeds(loader, measured, 6, 4, False)):
            totals.update(evaluate_feed(graph, session, feed, rows))
        seconds = time.monotonic()-start
        save(path, dict(utc=now(), updates=self.state["updates"], split="val", shard=shard,
                        warmup_queries=4, warmup_seconds=warm, timed_queries=len(measured),
                        seconds=seconds, queries_per_second=len(measured)/seconds,
                        counts=dict(totals), selection="first four warmup, following up to 64 exact mapped inputs"))

    def train(self):
        s = self.state
        if s["complete"]:
            self.progress("complete")
            return
        prefix = self.args.out/s["checkpoint"]
        tf.set_random_seed(self.args.seed)
        with tf.device("/gpu:0"):
            graph = Parallel(4)
        # Reuse the benchmark's native mapping to expose only master weights and active Adam slots.
        mapping = graph.restore._var_list
        if not isinstance(mapping, dict) or len(mapping) != 41:
            raise RuntimeError("Unexpected benchmark optimizer save map")
        graph.saver = tf.train.Saver(mapping, max_to_keep=0, save_relative_paths=True)
        graph.parameters = sum(int(np.prod(v.shape.as_list())) for v in graph.weights.values())
        cfg = tf.ConfigProto(intra_op_parallelism_threads=2, inter_op_parallelism_threads=2, allow_soft_placement=True)
        cfg.gpu_options.allow_growth = True
        cfg.gpu_options.visible_device_list = "0,1,2,3"
        with tf.Session(config=cfg) as session:
            devices = [d.name for d in session.list_devices() if d.device_type == "GPU"]
            if len(devices) != 4 or graph.parameters != 1802501:
                raise RuntimeError("The requested four-card RankDiff graph is unavailable")
            session.run(tf.global_variables_initializer())
            graph.saver.restore(session, str(prefix))
            session.run(graph.sync)
            reader = tf.train.load_checkpoint(str(prefix))
            if set(reader.get_variable_to_shape_map()) != set(mapping):
                raise ValueError("Checkpoint key set mismatch")
            for name, var in mapping.items():
                if not np.array_equal(reader.get_tensor(name), session.run(var)):
                    raise ValueError(f"Checkpoint tensor mismatch: {name}")
            save(self.args.out/f"restore-{s['updates']}.json",
                 dict(utc=now(), prefix=str(prefix), epoch=s["epoch"], split=s["split"], shard_position=s["shard_position"],
                      batch_position=s["batch_position"], updates=s["updates"], totals=s["totals"], devices=devices,
                      parameters=graph.parameters, verified_tensors=len(mapping), cpu_prefetch_threads=4, prefetch_batches=6))
            while not s["complete"]:
                split = s["split"]
                seq = shard_sequence(split, s["epoch"], self.manifest["splits"][split]["shards"], self.args.seed)
                if s["shard_position"] == len(seq):
                    self.finalize_split(graph, session)
                    continue
                shard = int(seq[s["shard_position"]])
                if not self.wait(split, shard):
                    self.persist(graph, session)
                    self.progress("waiting_for_shard", shard=shard)
                    return
                self.progress("running", shard=shard)
                with self.api.open_shard(self.args.cache, split, shard) as conn:
                    if not self.process(graph, session, conn, split, shard):
                        return
                s.update(shard_position=s["shard_position"]+1, batch_position=0)
                self.persist(graph, session)
                if split == "train" and not self.stop:
                    self.validation_probe(graph, session)
            self.progress("complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait-seconds", type=float, default=50.)
    p.add_argument("--checkpoint-updates", type=int, default=128)
    p.add_argument("--checkpoint-seconds", type=float, default=120.)
    args = p.parse_args()
    if min(args.checkpoint_updates, args.checkpoint_seconds, args.wait_seconds) <= 0:
        p.error("Expected positive checkpoint and wait intervals")
    cfg = read(args.out/"settings.json")
    for key in ("seed", "epochs", "batch", "atom_limit"):
        setattr(args, key, cfg[key])
    args.max_seconds = 0.
    with (args.out/"trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not read(args.out/"state.json")["checkpoint"]:
            raise RuntimeError("A committed training checkpoint is required")
        run = FourCardRun(args, cache)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(run, "stop", True))
        run.train()
        if not run.state["complete"]:
            raise SystemExit(75)


if __name__ == "__main__":
    main()
