"""Fit two independent Coley Rank-Diff models on small frozen training pools."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import rdBase

from .edits import identity
from .graph import RankDiff, pack_graphs
from .ranker import CandidatePool, training_rows


@dataclass
class Pool:
    graphs: tuple
    prior: np.ndarray
    products: tuple
    target: int | None

    def feed(self, model, graph_only):
        feed = dict(zip(model.inputs, self.graphs))
        feed[model.prior] = np.zeros_like(self.prior) if graph_only else self.prior
        if self.target is not None:
            feed[model.target] = self.target
        return feed


def cache_pool(reactant, candidates, gold):
    products = tuple(c.product for c in candidates)
    if len(set(products)) != len(products):
        raise ValueError("Duplicate products in a candidate pool")
    graphs = pack_graphs([reactant] + [c.mol for c in candidates])
    return Pool(graphs, np.asarray([c.prior for c in candidates], np.float32), products,
                products.index(gold) if gold in products else None)


def write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def build_pools(args):
    rows = []
    manifest = []
    outcomes = defaultdict(set)
    for row, (proposals, gold_edits, gold_product) in enumerate(training_rows(args.proposals, args.labels), 1):
        gold = identity(gold_product)
        outcomes[proposals["reactant"]].add(gold)
        native = CandidatePool(proposals, args.budget, lambda_q=1.)
        # Freeze the R-only result before the training helper can add or replace a candidate.
        natural = cache_pool(native.reactant, native.candidates, gold)
        _, injected = native.training_target(gold_edits, gold_product)
        order = np.random.default_rng(np.random.SeedSequence([args.seed, row])).permutation(len(native.candidates))
        supervised = cache_pool(native.reactant, [native.candidates[i] for i in order], gold)
        if supervised.target is None or (natural.target is None) != injected:
            raise ValueError(f"Inconsistent target at row {row}")
        rows.append((supervised, natural))
        manifest.append(dict(row=row, reactant=proposals["reactant"], product=gold, injected=bool(injected),
                             candidate_permutation=order.tolist(), gold_train_index=supervised.target,
                             gold_native_index=natural.target, native_products=natural.products,
                             train_products=supervised.products))
    if not rows:
        raise ValueError("Empty training fixture")
    return rows, dict(rows=manifest, duplicate_inputs_with_multiple_labels=sum(len(v) > 1 for v in outcomes.values()))


def summarize(scores, pools):
    """Conservative rank is the worst position among scores tied with the gold."""
    rows = []
    for i, (pool, values) in enumerate(zip(pools, scores), 1):
        values = np.asarray(values, np.float64)
        if len(values) != len(pool.products) or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores at row {i}")
        rank = margin = loss = None
        tied = 0
        if pool.target is not None:
            gold = values[pool.target]
            other = np.delete(values, pool.target)
            equal = np.isclose(other, gold, atol=1e-6, rtol=1e-7)
            tied = int(equal.sum())
            rank = 1 + tied + int(((other > gold) & ~equal).sum())
            margin = float(gold - np.max(other)) if len(other) else None
            loss = float(np.logaddexp.reduce(values - gold))
        rows.append(dict(row=i, pool_size=len(values), target_index=pool.target, rank=rank,
                         tied_competitors=tied, margin_to_best_other=margin, loss=loss,
                         highest_scoring_product=pool.products[int(np.argmax(values))]))
    return rows


def totals(rows):
    def hits(selected):
        return {f"top{k}": sum(r["rank"] is not None and r["rank"] <= k for r in selected) for k in (1, 3, 10)}
    visible = [r for r in rows if r["rank"] is not None]
    multi = [r for r in rows if r["pool_size"] > 1]
    return dict(rows=len(rows), visible=len(visible), **hits(rows), ties=sum(r["tied_competitors"] > 0 for r in visible),
                visible_only=dict(rows=len(visible), **hits(visible)), single_class=len(rows)-len(multi),
                mean_cross_entropy_visible=float(np.mean([r["loss"] for r in visible])) if visible else None,
                multiclass=dict(rows=len(multi), visible=sum(r["rank"] is not None for r in multi), **hits(multi)))


def evaluate(session, model, rows, graph_only):
    scores = [[session.run(model.score, pool.feed(model, graph_only)) for pool in view] for view in zip(*rows)]
    reports = [summarize(values, view) for values, view in zip(scores, zip(*rows))]
    stats = {name: totals(report) for name, report in zip(("supervised_pool", "native_pool"), reports)}
    return stats, reports, scores


def prior_stats(rows, zero=False):
    result = {}
    for name, pools in zip(("supervised_pool", "native_pool"), zip(*rows)):
        scores = [np.zeros_like(p.prior) if zero else p.prior for p in pools]
        result[name] = totals(summarize(scores, pools))
    return result


def run_mode(args, rows, mode, tf):
    graph_only = mode == "graph"
    root = args.out / mode
    root.mkdir()
    prefix = str(root / "model")
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    curve = []
    best = None
    best_epoch = 0
    best_scores = None
    best_reports = None
    best_value = None
    updates = 0
    perfect_streak = 0
    rng = np.random.default_rng(args.seed)
    with tf.Graph().as_default(), tf.Session(config=config) as session:
        tf.set_random_seed(args.seed)
        model = RankDiff(args.hidden, args.depth, args.lr)
        session.run(tf.global_variables_initializer())
        initial, initial_rows, _ = evaluate(session, model, rows, graph_only)
        curve.append(dict(epoch=0, metrics=initial))
        train_feeds = [supervised.feed(model, graph_only) for supervised, _ in rows]
        for epoch in range(1, args.epochs + 1):
            loss_values = []
            gradient_norms = []
            for i in rng.permutation(len(rows)):
                _, loss, grad = session.run((model.step, model.loss, model.gradient_norm), train_feeds[i])
                if not np.isfinite((loss, grad)).all():
                    raise ValueError(f"{mode} produced nonfinite training values at epoch {epoch}, row {i+1}")
                loss_values.append(float(loss))
                gradient_norms.append(float(grad))
                updates += 1
            point = dict(epoch=epoch, updates=updates, optimizer_loss=float(np.mean(loss_values)),
                         gradient_norm_mean=float(np.mean(gradient_norms)), gradient_norm_max=max(gradient_norms),
                         nonzero_gradient_rows=sum(g > 0 for g in gradient_norms))
            curve.append(point)
            if epoch != 1 and epoch != args.epochs and epoch % args.eval_every:
                continue
            current, detail, scores = evaluate(session, model, rows, graph_only)
            point["metrics"] = current
            metric = current["supervised_pool"]
            # Never let evaluation on un-injected pools select the checkpoint.
            value = (metric["multiclass"]["top1"], -metric["mean_cross_entropy_visible"])
            if best_value is None or value > best_value:
                best_epoch = epoch
                best_value = value
                best, best_scores, best_reports = current, scores, detail
                model.saver.save(session, prefix)
            all_fit = metric["multiclass"]["rows"] > 0 and metric["multiclass"]["top1"] == metric["multiclass"]["rows"]
            perfect_streak = perfect_streak + 1 if all_fit else 0
            print(f"{mode} epoch {epoch} supervised top1 {metric['top1']}/{len(rows)} "
                  f"native top1 {current['native_pool']['top1']}/{len(rows)} loss {metric['mean_cross_entropy_visible']:.5g}", flush=True)
            if perfect_streak >= 2:
                break

    meta = dict(hidden=args.hidden, depth=args.depth, learning_rate=args.lr, seed=args.seed,
                lambda_q=1., budget=args.budget, selected_epoch=best_epoch, optimizer="Adam",
                updates_at_checkpoint=best_epoch*len(rows), zero_all_priors=graph_only)
    write_json(Path(prefix + ".train.json"), meta)
    # Restore into a newly built graph with the public checkpoint metadata.
    with tf.Graph().as_default(), tf.Session(config=config) as session:
        tf.set_random_seed(args.seed)
        model = RankDiff(meta["hidden"], meta["depth"], meta["learning_rate"])
        model.saver.restore(session, prefix)
        restored, restored_rows, restored_scores = evaluate(session, model, rows, graph_only)
    if any(a["rank"] != b["rank"] for orig, replay in zip(best_reports, restored_rows)
           for a, b in zip(orig, replay)):
        raise ValueError(f"Reloaded product ranks differ for {mode}")
    max_error = max(float(np.max(np.abs(a-b))) for orig, reload in zip(best_scores, restored_scores)
                    for a,b in zip(orig, reload))
    if max_error > 1e-6:
        raise ValueError(f"Reloaded {mode} scores changed by {max_error}")
    reader = tf.train.load_checkpoint(prefix)
    slots = [n for n in reader.get_variable_to_shape_map() if n.endswith("/Adam")]
    active_slots = 0
    for n in reader.get_variable_to_shape_map():
        value = np.asarray(reader.get_tensor(n))
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {n}")
        active_slots += int(n in slots and np.any(value))
    write_json(root / "history.json", curve)
    write_json(root / "row_scores.json", {
        "supervised_initial": initial_rows[0], "native_initial": initial_rows[1],
        "supervised_learned": restored_rows[0], "native_learned": restored_rows[1],
    })
    return dict(prior_baseline=prior_stats(rows, zero=graph_only), initial=initial, learned=restored,
                checkpoint=prefix, selected_epoch=best_epoch, stopped_epoch=curve[-1]["epoch"],
                updates_executed=updates, updates_at_checkpoint=meta["updates_at_checkpoint"],
                reload_max_score_difference=max_error, adam_slots=len(slots), nonzero_adam_slots=active_slots,
                all_priors_zero=graph_only, all_multiclass_strict_top1=(
                    restored["supervised_pool"]["multiclass"]["rows"] > 0 and
                    restored["supervised_pool"]["multiclass"]["rows"] == restored["supervised_pool"]["multiclass"]["top1"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proposals", "labels", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.epochs, args.hidden, args.depth, args.eval_every) < 1 or args.budget < 3 or not 0 < args.lr < np.inf:
        parser.error("Expected positive epoch, model size, LR and evaluation interval, and budget >= 3")
    rdBase.DisableLog("rdApp.warning")
    args.out.mkdir(parents=True, exist_ok=False)
    rows, manifest = build_pools(args)
    manifest["input_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.proposals, args.labels)}
    write_json(args.out / "pools.json", manifest)
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    result = dict(rows=len(rows), budget=args.budget, hidden=args.hidden, depth=args.depth, learning_rate=args.lr,
                  tie_rule="gold gets worst rank among scores equal within atol 1e-6 and rtol 1e-7",
                  native_visible=sum(n.target is not None for _, n in rows),
                  gold_injected=sum(n.target is None for _, n in rows),
                  input_sha256=manifest["input_sha256"],
                  duplicate_inputs_with_multiple_labels=manifest["duplicate_inputs_with_multiple_labels"])
    for mode in ("joint", "graph"):
        result[mode] = run_mode(args, rows, mode, tf)
        write_json(args.out / "summary.json", result)


if __name__ == "__main__":
    main()
