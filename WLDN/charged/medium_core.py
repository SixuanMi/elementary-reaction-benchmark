"""Cache real canonical WLDN tensors on CPU and fit the full-size Core on GPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from time import time

import numpy as np
from rdkit import RDLogger, rdBase

from . import core


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[key] for key in f.files)


def write_batch(task):
    path, lines, labels = task
    if labels:
        inputs = [core.read_row(s) for s in lines]
        records = [core.prepare(r, "canonical") for r, _ in inputs]
        edits = [core.training_edits(rec, raw) for rec, (_, raw) in zip(records, inputs)]
    else:
        records = [core.prepare(r, "canonical") for r in lines]
    tensors = core.packed_inputs(records)
    if labels:
        tensors.extend(core.targets(records, edits))
    np.savez_compressed(path, *tensors)
    return dict(file=path.name, rows=len(records), max_atoms=max(len(r.ids) for r in records))


def setup_runtime():
    RDLogger.DisableLog("rdApp.warning")
    sys.path.insert(0, os.environ.get("COLEY_RUNTIME", str(core.DEFAULT_COLEY)))
    if os.environ.get("WLDN_KEEP_H", "1") != "1":
        raise ValueError("Explicit H nodes require WLDN_KEEP_H=1")


def prepare(args):
    # Make the cache visible only after every tensor and the manifest is written.
    if args.cache.exists():
        raise FileExistsError(args.cache)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    specs = dict(train=args.data / "train.proc", dev=args.data / "val.proc",
                 rank_train=args.rank_reactants or args.data / "rank_train.smi", val=args.data / "val.smi")
    lines = {k: p.read_text().splitlines() for k, p in specs.items()}
    if not all(lines.values()) or any(not s.strip() for part in lines.values() for s in part):
        raise ValueError("All splits must have nonempty records")
    if [s.split(">", 1)[0] for s in lines["dev"]] != lines["val"]:
        raise ValueError("Validation reactions and pure-reactant file disagree")
    if not set(lines["rank_train"]) <= {s.split(">", 1)[0] for s in lines["train"]}:
        raise ValueError("Ranker training reactants must come from the Core train split")
    # Freeze independent randomized batches. All rows participate once per epoch.
    rng = np.random.default_rng(args.seed)
    lines["train"] = [lines["train"][i] for i in rng.permutation(len(lines["train"]))]
    with TemporaryDirectory(dir=args.cache.parent) as temp:
        target = Path(temp) / "cache"
        target.mkdir()
        manifest = dict(version=1, rdkit=rdBase.rdkitVersion, batch=args.batch, pack_seed=args.seed,
                        sources={k: {"file": str(p.resolve()), "sha256": sha256(p)} for k,p in specs.items()},
                        prepare_started=time(), splits={})
        with ProcessPoolExecutor(args.workers, initializer=setup_runtime) as pool:
            for name, rows in lines.items():
                labeled = name in {"train", "dev"}
                tasks = [(target / f"{name}-{i // args.batch:05d}.npz", rows[i:i+args.batch], labeled)
                         for i in range(0, len(rows), args.batch)]
                manifest["splits"][name] = list(pool.map(write_batch, tasks))
                if not labeled:
                    copyfile(specs[name], target / (name + ".smi"))
                print(f"prepared {name}: {len(rows)} rows in {len(tasks)} batches", flush=True)
        manifest["prepare_finished"] = time()
        core.write_json(target / "manifest.json", manifest)
        target.rename(args.cache)


def check_cache(cache):
    m = json.loads((cache / "manifest.json").read_text())
    if m["version"] != 1 or m["rdkit"] != rdBase.rdkitVersion:
        raise ValueError("Cache schema or RDKit version differs from this environment")
    return m


def load_split(cache, manifest, split):
    paths = [cache / row["file"] for row in manifest["splits"][split]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(load_arrays, paths))


def loss_epoch(session, graph, batches, train, rng, lr):
    slots = graph["inputs"] + graph["labels"]
    steps = rng.permutation(len(batches)) if train else range(len(batches))
    fetch = [graph["losses"], graph["update"]] if train else [graph["losses"]]
    total = np.zeros(2)
    seen = 0
    for i in steps:
        batch = batches[i]
        feed = dict(zip(slots, batch))
        if train:
            feed[graph["lr"]] = lr
        values = session.run(fetch, feed)[0]
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite loss in batch {i}")
        size = len(batch[0])
        total += np.asarray(values) * size
        seen += size
    return (total / seen).tolist()


def train(args):
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Medium Core requires a physical GPU")
    manifest = check_cache(args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    graph = core.make_graph(300, 3, args.seed, training=True, symmetry="canonical")
    config = core.model_config(300, 3, args.seed, "canonical", tf.__version__)
    saver = tf.train.Saver(max_to_keep=2, save_relative_paths=True)
    shapes = {v.name: v.shape.as_list() for v in tf.trainable_variables()}
    result = dict(trainable_parameters=sum(int(np.prod(s)) for s in shapes.values()), variables=shapes,
                  epochs=args.epochs, batch=manifest["batch"], seed=args.seed, lr=args.lr,
                  rdkit=manifest["rdkit"], cache_sha256=sha256(args.cache / "manifest.json"),
                  train_rows=sum(s["rows"] for s in manifest["splits"]["train"]),
                  val_rows=sum(s["rows"] for s in manifest["splits"]["dev"]),
                  epoch_batching="Fixed seed-shuffled minibatch membership, shuffled minibatch order each epoch",
                  model_selection="Predeclared final epoch", started=time(), curve=[])
    core.write_json(args.out / "config.json", config)
    training = load_split(args.cache, manifest, "train")
    validation = load_split(args.cache, manifest, "dev")
    result["cache_loaded"] = time()
    print(f"Core: {len(training)} cached train batches, {result['trainable_parameters']} trainable parameters", flush=True)
    audit_feed = dict(zip(graph["inputs"], validation[0][:7]))
    with core.tf_session(tf) as session:
        session.run(tf.global_variables_initializer())
        for epoch in range(1, args.epochs + 1):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
            start = time()
            train_loss = loss_epoch(session, graph, training, True, rng, args.lr)
            train_end = time()
            val_loss = loss_epoch(session, graph, validation, False, rng, args.lr)
            point = dict(epoch=epoch, train_start=start, train_end=train_end,
                         validation_end=time(), train_bce=train_loss, validation_bce=val_loss,
                         train_rows_per_second=result["train_rows"] / (train_end - start))
            result["curve"].append(point)
            print(json.dumps(point, allow_nan=False), flush=True)
            with (args.out / "curve.jsonl").open("a") as out:
                print(json.dumps(point, allow_nan=False), file=out)
            if epoch == args.epochs or epoch % 4 == 0:
                prefix = saver.save(session, str(args.out / "model"), global_step=epoch * len(training))
        before = session.run(graph["logits"], audit_feed)
    del training
    result.update(steps=len(manifest["splits"]["train"])*args.epochs, checkpoint=Path(prefix).name,
                  training_end=time(), examples_seen=result["train_rows"]*args.epochs)
    with core.tf_session(tf) as restored:
        saver.restore(restored, prefix)
        after = restored.run(graph["logits"], audit_feed)
        result["restore_max_abs_logit_error"] = [float(np.max(np.abs(x-y))) for x,y in zip(before, after)]
        if not all(np.allclose(x, y, atol=2e-5, rtol=1e-5) for x,y in zip(before, after)):
            raise ValueError("Restored checkpoint failed the logit comparison")
        # The export cache contains only tensors built from pure reactant files.
        out = args.out / "logits"
        out.mkdir()
        for split in ("rank_train", "val"):
            rows = manifest["splits"][split]
            for record, tensors in zip(rows, load_split(args.cache, manifest, split)):
                if len(tensors) != len(graph["inputs"]):
                    raise ValueError("Unexpected labeled tensors for R-only inference")
                scores = restored.run(graph["logits"], dict(zip(graph["inputs"], tensors)))
                if not all(np.isfinite(s).all() for s in scores):
                    raise FloatingPointError("Nonfinite prediction")
                np.savez(out / record["file"], *scores)
    result["inference_end"] = time()
    core.write_json(args.out / "training.json", result)


def export(args):
    manifest = check_cache(args.cache)
    info = json.loads((args.model_dir / "training.json").read_text())
    if info["cache_sha256"] != sha256(args.cache / "manifest.json"):
        raise ValueError("The restored model and output reactants must use the same cache")
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("rank_train", "val"):
        path = args.out / (split + ".core.jsonl")
        if path.exists():
            raise FileExistsError(path)
        rows = (args.cache / (split + ".smi")).read_text().splitlines()
        if sha256(args.cache / (split + ".smi")) != manifest["sources"][split]["sha256"]:
            raise ValueError("Cached reactant file failed checksum")
        with TemporaryDirectory(dir=args.out) as temp:
            dst = Path(temp) / "rows.jsonl"
            offset = 0
            with dst.open("w") as sink:
                for item in manifest["splits"][split]:
                    records = [core.prepare(s, "canonical") for s in rows[offset:offset+item["rows"]]]
                    scores = load_arrays(args.model_dir / "logits" / item["file"])
                    if len(records) != item["rows"] or any(len(s) != len(records) for s in scores):
                        raise ValueError("R-only records and compact logits have different lengths")
                    for result in core.predictions(records, scores):
                        print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=sink)
                    offset += len(records)
            if offset != len(rows):
                raise ValueError("Mismatched export row counts")
            os.link(dst, path)
        print(f"exported {offset} rows to {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--rank-reactants", type=Path)
    prep.add_argument("--batch", type=int, default=128)
    prep.add_argument("--workers", type=int, default=8)
    prep.add_argument("--seed", type=int, default=42)
    fit = modes.add_parser("train")
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--lr", type=float, default=.001)
    fit.add_argument("--seed", type=int, default=42)
    fmt = modes.add_parser("export")
    fmt.add_argument("--model-dir", type=Path, required=True)
    for mode in (prep, fit, fmt):
        mode.add_argument("--cache", type=Path, required=True)
    for mode in (fit, fmt):
        mode.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if any(getattr(args, k, 1) <= 0 for k in ("epochs", "batch", "workers", "lr")):
        p.error("Epochs, batch size, worker count and learning rate must be positive")
    setup_runtime()
    {"prepare": prepare, "train": train, "export": export}[args.mode](args)


if __name__ == "__main__":
    main()
