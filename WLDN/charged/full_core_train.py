"""Fit the canonical Coley Core on every batch of a frozen train/validation cache."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np


def atomic_text(path, text):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def write_json(path, record):
    atomic_text(path, json.dumps(record, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def accumulator():
    return dict(batches=0, rows=0, bond_sum=0., charge_sum=0., seconds=0.)


def average(acc):
    return {k: acc[k+"_sum"] / acc["rows"] for k in ("bond", "charge")}


def rate(args, epoch, completed_steps):
    exponent = completed_steps // args.decay_steps if args.decay_steps else epoch - 1
    return args.lr * args.decay ** exponent


def new_state():
    return dict(epoch=1, step=0, latest=None, best=None, best_epoch=None, best_val_loss=None,
                no_improvement=0, phase="train", train=accumulator(), val=accumulator(),
                history=[], started_at=time.time(), finished=False)


def publish_pointer(path, prefix):
    # The prefix is a relative filename within this directory.
    atomic_text(path / "checkpoint", 'model_checkpoint_path: "' + prefix + '"\n')


def remove_old_weights(folder, old):
    if old is not None:
        for path in folder.glob(old + ".*"):
            path.unlink()


def commit(out, state, saver, session):
    old = state["latest"]
    name = "model-" + str(state["step"])
    if old != name:
        saver.save(session, str(out/"latest"/name), write_meta_graph=False, write_state=False)
        state["latest"] = name
    write_json(out/"state.json", state)
    publish_pointer(out/"latest", name)
    if state["best"]:
        publish_pointer(out/"best", state["best"])
    if old != name:
        remove_old_weights(out/"latest", old)


def record_best(out, state, saver, session, graph, probe):
    name = "model-" + str(state["step"])
    saver.save(session, str(out/"best"/name), write_state=False, write_meta_graph=False)
    reference = session.run(graph["logits"], dict(zip(graph["inputs"], probe)))
    path = out/"best"/(name + ".probe.npz")
    with path.with_suffix(".tmp").open("wb") as sink:
        np.savez(sink, *reference)
    os.replace(path.with_suffix(".tmp"), path)
    state.update(best=name, best_epoch=state["epoch"], no_improvement=0)


def verify_best(tf, core, args, state, probe):
    with tf.Graph().as_default():
        graph = core.make_graph(300, 3, args.seed, False, symmetry="canonical")
        saver = tf.train.Saver()
        prefix = tf.train.latest_checkpoint(str(args.out/"best"))
        if not prefix or Path(prefix).name != state["best"]:
            raise RuntimeError("Best inference checkpoint pointer disagrees with committed training state")
        with core.tf_session(tf) as session:
            saver.restore(session, prefix)
            logits = session.run(graph["logits"], dict(zip(graph["inputs"], probe)))
        with np.load(prefix+".probe.npz", allow_pickle=False) as reference:
            errors = []
            for i, scores in enumerate(logits):
                expected = reference["arr_"+str(i)]
                np.testing.assert_allclose(scores, expected, atol=2e-5, rtol=1e-5)
                errors.append(float(np.max(np.abs(scores-expected))))
    return errors


def run_batches(args, cache_api, manifest, state, graph, session, saver, stop):
    split = state["phase"]
    train = split == "train"
    acc = state[split]
    info = manifest["splits"][split]
    slots = graph["inputs"] + graph["labels"]
    fetch = [graph["losses"], graph["update"]] if train else [graph["losses"]]
    start = time.monotonic()
    batches = cache_api.iter_batches(args.cache, manifest, split, args.seed, state["epoch"],
                                     start_batch=acc["batches"], prefetch=args.prefetch)
    try:
        for tensors in batches:
            feed = dict(zip(slots, tensors))
            lr = rate(args, state["epoch"], state["step"])
            if train:
                feed[graph["lr"]] = lr
            bond, charge = session.run(fetch, feed)[0]
            if not math.isfinite(bond) or not math.isfinite(charge):
                raise FloatingPointError(f"Nonfinite {split} loss at epoch {state['epoch']} batch {acc['batches']+1}")
            size = len(tensors[0])
            acc["batches"] += 1
            acc["rows"] += size
            acc["bond_sum"] += float(bond) * size
            acc["charge_sum"] += float(charge) * size
            acc["seconds"] += time.monotonic() - start
            if train:
                state["step"] += 1
            if acc["batches"] % args.log_every == 0 or acc["batches"] == info["batches"]:
                print(f"epoch={state['epoch']} split={split} batch={acc['batches']}/{info['batches']} "
                      f"step={state['step']} rows={acc['rows']} lr={lr:.9g} "
                      f"running_bce={(acc['bond_sum']+acc['charge_sum'])/acc['rows']:.5f}", flush=True)
            if stop[0] or acc["batches"] % args.checkpoint_every == 0:
                commit(args.out, state, saver, session)
            if stop[0]:
                print("Termination requested; the current batch and optimizer state are committed.", flush=True)
                raise SystemExit(75)
            start = time.monotonic()
    finally:
        if hasattr(batches, "close"):
            batches.close()
    if acc["rows"] != info["rows"] or acc["batches"] != info["batches"]:
        raise RuntimeError(f"Incomplete {split} epoch: {acc}")


def fit(args):
    import tensorflow.compat.v1 as tf
    from . import core, full_core_cache
    from .medium_core import setup_runtime

    setup_runtime()
    tf.disable_v2_behavior()
    devices = tf.config.list_physical_devices("GPU")
    if not args.allow_cpu and len(devices) != 1:
        raise RuntimeError(f"Expected one physical GPU, found {devices}")
    manifest = full_core_cache.read_manifest(args.cache)
    model = core.model_config(300, 3, args.seed, "canonical", tf.__version__)
    settings = dict(model=model, loss="per-reaction sum of masked bond and charge BCE", optimizer="Adam",
                    clipnorm=5., lr=args.lr, decay=args.decay, decay_steps=args.decay_steps,
                    decay_unit="steps" if args.decay_steps else "epoch", max_epochs=args.epochs,
                    patience=args.patience, selection="minimum full validation bond+charge BCE",
                    manifest_sha256=hashlib.sha256((args.cache/"manifest.json").read_bytes()).hexdigest(),
                    batch=manifest["batch_size"], rows={s:manifest["splits"][s]["rows"] for s in ("train","val")})
    settings = json.loads(json.dumps(settings))
    spec = args.out/"settings.json"
    if spec.exists():
        if read(spec) != settings:
            raise ValueError("Existing training settings differ. Choose a fresh output path.")
    else:
        if set(args.out.iterdir()) - {args.out/".lock", args.out/"settings.json.tmp"}:
            raise ValueError("Unrecognized files in output directory")
        write_json(spec, settings)
    for name in ("best","latest"):
        folder = args.out/name
        folder.mkdir(exist_ok=True)
        write_json(folder/"config.json", model)
    graph = core.make_graph(300, 3, args.seed, True, symmetry="canonical")
    nparams = sum(int(np.prod(v.shape.as_list())) for v in tf.trainable_variables())
    if nparams != 811230:
        raise ValueError(f"Unexpected canonical Core parameter count {nparams}")
    saver = tf.train.Saver(max_to_keep=0)
    best_saver = tf.train.Saver(tf.trainable_variables(), max_to_keep=0)
    probe = core.packed_inputs([core.prepare("[H:3][O:1][H:2].[Na+:4]", "canonical")])
    state = read(args.out/"state.json") if (args.out/"state.json").exists() else new_state()
    stop = [False]

    def stop_after_batch(signum, frame):
        stop[0] = True

    signal.signal(signal.SIGTERM, stop_after_batch)
    signal.signal(signal.SIGINT, stop_after_batch)
    with core.tf_session(tf) as session:
        if state["latest"]:
            saver.restore(session, str(args.out/"latest"/state["latest"]))
            print(f"Resumed optimizer at step {state['step']}, epoch {state['epoch']}, phase {state['phase']}", flush=True)
        else:
            session.run(tf.global_variables_initializer())
        while not state["finished"]:
            if state["phase"] == "train":
                run_batches(args, full_core_cache, manifest, state, graph, session, saver, stop)
                state["phase"] = "val"
                commit(args.out, state, saver, session)
            run_batches(args, full_core_cache, manifest, state, graph, session, saver, stop)
            train = average(state["train"])
            val = average(state["val"])
            val_loss = val["bond"] + val["charge"]
            old_best = state["best"]
            if old_best is None or val_loss < state["best_val_loss"]:
                record_best(args.out,state,best_saver,session,graph,probe)
                state["best_val_loss"] = val_loss
            else:
                state["no_improvement"] += 1
            epoch = state["epoch"]
            steps = state["train"]["batches"]
            point = dict(epoch=epoch, end_step=state["step"], train_bce=train, val_bce=val,
                         val_loss=val_loss, train_loss=sum(train.values()),
                         train_rows=state["train"]["rows"], val_rows=state["val"]["rows"],
                         train_seconds=state["train"]["seconds"], val_seconds=state["val"]["seconds"],
                         learning_rate_start=rate(args,epoch,state["step"]-steps),
                         learning_rate_end=rate(args,epoch,state["step"]-1),
                         best_epoch=state["best_epoch"], no_improvement=state["no_improvement"],
                         finished_at=time.time())
            state["history"].append(point)
            if epoch >= args.epochs or state["no_improvement"] >= args.patience:
                state["finished"] = True
                state["stop_reason"] = "patience" if state["no_improvement"] >= args.patience else "epoch_limit"
            else:
                state.update(epoch=epoch+1, phase="train", train=accumulator(), val=accumulator())
            commit(args.out, state, saver, session)
            if old_best != state["best"]:
                remove_old_weights(args.out/"best",old_best)
            print(json.dumps(point), flush=True)
    # Synchronize the inference pointer after interruptions between manifest and pointer publication.
    publish_pointer(args.out/"best", state["best"])
    errors = verify_best(tf, core, args, state, probe)
    write_json(args.out/"training.json",dict(settings=settings, parameters=nparams, best_checkpoint=state["best"],
               best_epoch=state["best_epoch"], best_val_loss=state["best_val_loss"], completed_epochs=len(state["history"]),
               total_steps=state["step"], stop_reason=state["stop_reason"], history=state["history"],
               restored_inference_max_abs_logit_errors=errors, finished_at=time.time()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--decay", type=float, default=.9)
    p.add_argument("--decay-steps", type=int, help="Optional alternative to the default epoch-based decay")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--prefetch", type=int, default=8)
    p.add_argument("--allow-cpu", action="store_true", help="Permit CPU for small verification fixtures")
    args = p.parse_args()
    if min(args.prefetch,args.epochs,args.patience,args.checkpoint_every,args.log_every) < 1 or (
            args.decay_steps is not None and args.decay_steps < 1) or not (
            0 < args.decay <= 1 and 0 < args.lr < math.inf):
        p.error("Invalid optimizer or run limits")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args)


if __name__ == "__main__":
    main()
