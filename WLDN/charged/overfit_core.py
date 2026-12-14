"""Fit the production charged Core on one cached frozen training batch."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from rdkit import RDLogger, rdBase

from . import core
from .edits import decode, direct_edit, identity

SEED, HIDDEN, DEPTH = 42, 300, 3


def learning_rate(step, steps):
    warmup = min(50, max(1, steps // 10))
    high, low = 0.0008, 0.00005
    if step <= warmup:
        return high * (0.2 + 0.8 * step / warmup)
    start_decay = max(warmup, steps // 2)
    fraction = max(0., (step - start_decay) / max(1, steps - start_decay))
    return low + (high - low) * 0.5 * (1. + math.cos(math.pi * fraction))


def action_counts(selected, gold):
    a, b = set(selected), set(gold)
    return {"tp": len(a & b), "fp": len(a - b), "fn": len(b - a), "exact": a == b}


def diagnostics(records, gold, products, logits, original_edits=None):
    totals = Counter()
    rows = []
    for row_id, (r, e, p, pred) in enumerate(zip(records, gold, products, core.predictions(records, logits)), 1):
        edits = direct_edit(pred["bonds"], pred["charges"])
        row = {"row": row_id, "reactant": r.reactant, "gold_edits": e.as_dict(),
               "direct_edits": edits.as_dict(), "gold_product_identity": p}
        if original_edits is not None:
            original = original_edits[row_id - 1]
            row["original_gold_edits"] = original.as_dict()
            for name, exact in (("original_bonds_exact", original.bonds == edits.bonds),
                                ("original_charges_exact", original.charges == edits.charges),
                                ("original_joint_exact", original == edits)):
                row[name] = exact
                totals[name] += exact
        for head in ("bonds", "charges"):
            # Raw decisions include every strictly positive legal Core logit.
            # The production direct decoder resolves conflicts and per-type caps.
            raw = [tuple(a[:-1]) for a in pred[head] if a[-1] > 0]
            wanted = getattr(e, head)
            for kind, selected in (("raw", raw), ("direct", getattr(edits, head))):
                name = f"{kind}_{head}"
                row[name] = action_counts(selected, wanted)
                for k, value in row[name].items():
                    totals[f"{name}_{k}"] += value
        try:
            with rdBase.BlockLogs():
                actual = identity(decode(r.reactant, edits))
            error = None
        except (ValueError, KeyError, RuntimeError) as exc:
            actual, error = None, str(exc)
        row.update(direct_product_identity=actual, decode_error=error,
                   direct_product_exact=actual == p, direct_joint_exact=edits == e,
                   raw_joint_exact=row["raw_bonds"]["exact"] and row["raw_charges"]["exact"])
        totals["direct_valid"] += actual is not None
        for name in ("direct_product_exact", "direct_joint_exact", "raw_joint_exact"):
            totals[name] += row[name]
        rows.append(row)
    return dict(totals), rows


def weight_changes(variables, initial, current):
    squared = Counter()
    for variable, before, after in zip(variables, initial, current):
        change = np.linalg.norm((after - before).astype(np.float64))
        name = variable.name.split("/", 1)[0]
        squared[name] += float(change) ** 2
    return {k: math.sqrt(v) for k, v in sorted(squared.items())}


def load_data(path, symmetry="none"):
    raw = path.read_bytes()
    records, gold, products = [], [], []
    for i, line in enumerate(raw.decode().splitlines(), 1):
        r, edits = core.read_row(line)
        product = line.split()[0].split(">")[2]
        product_id = identity(product)
        if identity(decode(r, edits)) != product_id:
            raise ValueError(f"Gold edits failed reference replay on row {i}")
        records.append(core.prepare(r, symmetry))
        gold.append(edits)
        products.append(product_id)
    if not records:
        raise ValueError("Empty frozen training set")
    return records, gold, products, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--symmetry", choices=("none", "canonical"), default="none")
    args = parser.parse_args()
    if not 1 <= args.steps <= 2400:
        parser.error("--steps must be in [1, 2400] for this bounded full-batch experiment")
    sys.path.insert(0, os.environ.get("COLEY_RUNTIME", str(core.DEFAULT_COLEY)))
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    RDLogger.DisableLog("rdApp.warning")
    records, original_edits, products, digest = load_data(args.train, args.symmetry)
    edits = [core.training_edits(record, raw) for record, raw in zip(records, original_edits)]
    original_diagnostics = original_edits if args.symmetry == "canonical" else None
    if original_diagnostics is not None:
        for i, (rec, e, p) in enumerate(zip(records, edits, products), 1):
            if identity(decode(rec.reactant, e)) != p:
                raise ValueError(f"Canonical joint edits changed the gold product at row {i}")
    g = core.make_graph(HIDDEN, DEPTH, SEED, training=True, symmetry=args.symmetry)
    trainable = tf.trainable_variables()
    cached = core.packed_inputs(records)
    labels = core.targets(records, edits)
    feed = dict(zip(g["inputs"], cached))
    feed.update(zip(g["labels"], labels))
    best_saver = tf.train.Saver(max_to_keep=2, save_relative_paths=True)
    final_saver = tf.train.Saver(max_to_keep=1, save_relative_paths=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    final_dir = out / "final"
    final_dir.mkdir()
    config = core.model_config(HIDDEN, DEPTH, SEED, args.symmetry, tf.__version__)
    core.write_json(out / "config.json", config)
    core.write_json(final_dir / "config.json", config)
    started = monotonic()
    curve = []
    best_bce = math.inf
    first_exact = None
    optimizer_gradient_peak = 0.
    gpu_ops = {}
    with core.tf_session(tf) as session, (out / "curve.jsonl").open("x") as log:
        gpu_devices = [d.name for d in session.list_devices() if d.device_type == "GPU"]
        if not gpu_devices:
            raise RuntimeError("GPU training requested; no GPU in TensorFlow session")
        session.run(tf.global_variables_initializer())
        initial = session.run(trainable)
        for step in range(args.steps + 1):
            lr = learning_rate(max(step, 1), args.steps)
            if step:
                feed[g["lr"]] = lr
                options = tf.RunOptions(output_partition_graphs=True) if step == 1 else None
                meta = tf.RunMetadata() if step == 1 else None
                _, norm, losses = session.run((g["update"], g["norm"], g["losses"]), feed,
                                              options=options, run_metadata=meta)
                if not np.isfinite([norm, *losses]).all():
                    raise FloatingPointError(f"Nonfinite gradient or BCE before update {step}")
                optimizer_gradient_peak = max(optimizer_gradient_peak, float(norm))
                if meta is not None:
                    ops = Counter(node.op for partition in meta.partition_graphs for node in partition.node
                                  if "GPU:" in node.device.upper())
                    gpu_ops = dict(ops)
            if step % 50 and step != args.steps:
                continue
            losses, logits = session.run((g["losses"], g["logits"]), feed)
            bond, charge = map(float, losses)
            total = bond + charge
            if not math.isfinite(total):
                raise FloatingPointError(f"Nonfinite full-batch BCE at update {step}")
            counts, rows = diagnostics(records, edits, products, logits, original_diagnostics)
            metrics = dict(step=step, learning_rate=lr if step else None, bond_bce=bond, charge_bce=charge,
                           train_bce=total, seconds=monotonic()-started, **counts)
            curve.append(metrics)
            print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
            print(f"step={step} train_bce={total:.6g} bonds={counts['direct_bonds_exact']}/{len(rows)} "
                  f"charges={counts['direct_charges_exact']}/{len(rows)} "
                  f"product={counts['direct_product_exact']}/{len(rows)}", flush=True)
            if first_exact is None and counts["direct_joint_exact"] == len(rows):
                first_exact = step
            if total < best_bce:
                best_bce = total
                best = dict(metrics=metrics, rows=rows)
                best["checkpoint"] = Path(best_saver.save(session, str(out / "model"), global_step=step)).name
                best["weight_delta_l2"] = weight_changes(trainable, initial, session.run(trainable))
        final = dict(metrics=metrics, rows=rows, weight_delta_l2=weight_changes(trainable, initial, session.run(trainable)))
        final["checkpoint"] = str(Path("final") / Path(final_saver.save(session, str(final_dir / "model"), global_step=step)).name)
        if not any(v > 0 for v in final["weight_delta_l2"].values()):
            raise ValueError("No trainable weight changed")
    best_path = tf.train.latest_checkpoint(str(out))
    if not best_path or Path(best_path).name != best["checkpoint"]:
        raise RuntimeError("Selected checkpoint is not the inference default")
    with core.tf_session(tf) as restored:
        best_saver.restore(restored, best_path)
        replay_loss, replay_logits = restored.run((g["losses"], g["logits"]), feed)
    replay_counts, _ = diagnostics(records, edits, products, replay_logits, original_diagnostics)
    if (not math.isclose(sum(map(float, replay_loss)), best_bce, rel_tol=1e-5, abs_tol=1e-6) or
            any(best["metrics"][key] != value for key, value in replay_counts.items())):
        raise RuntimeError("Restored best checkpoint does not reproduce selection diagnostics")
    core.write_json(out / "overfit.json", {
        "train": str(args.train.resolve()), "train_sha256": digest, "rows": len(records),
        "steps": args.steps, "seed": SEED, "hidden": HIDDEN, "depth": DEPTH,
        "symmetry": args.symmetry, "rows_with_relabelled_joint_edits": sum(e != o for e, o in zip(edits, original_edits)),
        "batch_size": len(records), "input_shapes": [list(a.shape) for a in cached],
        "label_shapes": [list(a.shape) for a in labels], "production_core_sha256": hashlib.sha256(
            Path(core.__file__).read_bytes()).hexdigest(),
        "optimizer": "production Adam and global-norm clipping at 5",
        "lr_schedule": "linear warmup to 0.0008 (<=50 steps), hold through 50%, cosine decay to 0.00005",
        "selection": "minimum full-batch train BCE at step 0, multiples of 50 and the final step",
        "gpu_devices": gpu_devices, "first_update_gpu_ops": gpu_ops, "finite_updates": args.steps,
        "first_update_gpu_matmul_verified": any("MatMul" in op for op in gpu_ops),
        "max_gradient_norm_before_clipping": optimizer_gradient_peak, "best_checkpoint_reloaded": True,
        "initial": curve[0], "best": best, "final": final,
        "first_evaluated_step_all_direct_edits_exact": first_exact,
        "all_raw_edits_exact_at_best": best["metrics"]["raw_joint_exact"] == len(records),
        "all_products_exact_at_best": best["metrics"]["direct_product_exact"] == len(records),
        "final_minus_best_bce": final["metrics"]["train_bce"] - best_bce,
        "evaluation_bce_increases": sum(b["train_bce"] > a["train_bce"] for a,b in zip(curve, curve[1:])),
        "seconds": monotonic() - started,
    })


if __name__ == "__main__":
    main()
