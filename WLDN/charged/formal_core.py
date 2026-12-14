"""Freeze the Core selected by full validation BCE and verify downstream input provenance."""
import argparse
from pathlib import Path
import json
import hashlib
import math
import shutil
from tempfile import TemporaryDirectory


RULE = "minimum_full_validation_bce_earliest_epoch"
SPLITS = {
    "train": (2808778, "4166eb9225400e2f71b06decb889068d8ad062c66324561ea8c9675d5c14f2fe"),
    "val": (351080, "b5123089a3493b161014d124837611ac374f7276f9c806b42a4192e6bfde0e15"),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_splits(sources):
    if set(sources) != set(SPLITS):
        raise ValueError("Expected only the locked QMER-7 train and validation splits")
    for k, expected in SPLITS.items():
        if (sources[k]["rows"], sources[k]["sha256"]) != expected:
            raise ValueError(f"Unexpected {k} split")


def best_epoch(report, seed):
    settings = report["settings"]
    hist = report["history"]
    if settings["model"]["seed"] != seed or settings["selection"] != "minimum full validation bond+charge BCE":
        raise ValueError("Wrong Core seed or selection metric")
    # Use the same fixed search horizon as the seed-42 retraining.
    if settings["max_epochs"] != 50 or report["completed_epochs"] != 50 or len(hist) != 50:
        raise ValueError("Formal selection requires the complete 50-epoch training history")
    for i, row in enumerate(hist, 1):
        if row["epoch"] != i or row["end_step"] != i * math.ceil(SPLITS["train"][0] / settings["batch"]):
            raise ValueError(f"Invalid epoch/step at history entry {i}")
        if any(row[k+"_rows"] != v[0] for k,v in SPLITS.items()):
            raise ValueError(f"Incomplete split at epoch {i}")
        losses = [row["val_bce"][key] for key in ("bond","charge")]
        if not all(math.isfinite(x) and x >= 0 for x in losses) or not math.isclose(
                row["val_loss"], sum(losses), rel_tol=1e-12):
            raise ValueError(f"Invalid full validation BCE at epoch {i}")
    selected = min(hist, key=lambda row: (row["val_loss"], row["epoch"]))
    if (selected["epoch"], selected["val_loss"], f"model-{selected['end_step']}") != (
            report["best_epoch"], report["best_val_loss"], report["best_checkpoint"]):
        raise ValueError("Saved best checkpoint disagrees with full validation history")
    return selected


def checkpoint_files(directory, prefix):
    shards = sorted(directory.glob(prefix+".data-*-of-*"))
    # TensorFlow names every shard with its ordinal and the total shard count.
    if not shards or [p.name for p in shards] != [
            f"{prefix}.data-{i:05d}-of-{len(shards):05d}" for i in range(len(shards))]:
        raise ValueError("Incomplete checkpoint data shards")
    return [directory/(prefix+".index"), *shards]


def verify_selection(directory, seed):
    directory = Path(directory)
    lock = read(directory/"selection.json")
    report = read(directory/"core-training.json")
    selected = best_epoch(report, seed)
    prefix = f"model-{selected['end_step']}"
    if (lock["rule"], lock["seed"], lock["epoch"], lock["step"], lock["prefix"], lock["val_loss"]) != (
            RULE, seed, selected["epoch"], selected["end_step"], prefix, selected["val_loss"]):
        raise ValueError("Checkpoint selection does not match the validation-only rule")
    check_splits(lock["sources"])
    if lock["training_sha256"] != sha(directory/"core-training.json") or (
            lock["core_manifest_sha256"] != report["settings"]["manifest_sha256"]):
        raise ValueError("Core selection evidence has changed")
    if read(directory/"config.json") != report["settings"]["model"] or (
            (directory/"checkpoint").read_text().strip() != f'model_checkpoint_path: "{prefix}"'):
        raise ValueError("Core config/pointer mismatch")
    if lock["checkpoint_sha256"] != {p.name: sha(p) for p in checkpoint_files(directory, prefix)}:
        raise ValueError("Frozen Core weights do not match selection")
    return lock


def select(training, manifest, seed, out):
    report = read(training/"training.json")
    data = read(manifest)
    check_splits(data["sources"])
    selected = best_epoch(report, seed)
    cache_sha = sha(manifest)
    if report["settings"]["manifest_sha256"] != cache_sha:
        raise ValueError("Training used a different Core cache")
    prefix = report["best_checkpoint"]
    source = training/"best"
    files = checkpoint_files(source, prefix)
    lock = dict(rule=RULE, seed=seed, epoch=selected["epoch"], step=selected["end_step"],
                prefix=prefix, val_loss=selected["val_loss"], val_bce=selected["val_bce"],
                sources=data["sources"], core_manifest_sha256=cache_sha,
                training_sha256=sha(training/"training.json"), training_path=str(training.resolve()),
                checkpoint_sha256={p.name: sha(p) for p in files})
    if out.exists():
        if lock != verify_selection(out, seed):
            raise ValueError("Existing Core freeze belongs to a different training run")
        return lock
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/"core"
        stage.mkdir()
        for p in [*files, source/"config.json", source/"checkpoint"]:
            shutil.copyfile(p, stage/p.name)
        shutil.copyfile(training/"training.json", stage/"core-training.json")
        (stage/"selection.json").write_text(json.dumps(lock, indent=2, allow_nan=False)+"\n")
        verify_selection(stage, seed)
        stage.rename(out)
    return lock


def verify_training_index(cache, seed):
    manifest = read(Path(cache)/"manifest.json")
    check_splits(manifest["splits"])
    if manifest["seed"] != seed or any(split["seed"] != seed for split in manifest["splits"].values()):
        raise ValueError("Ranker index is from a different seed")


def verify_training_cache(cache, seed):
    cache = Path(cache)
    core = cache.parent/"core"
    selection = verify_selection(core, seed)
    verify_training_index(cache, seed)
    spec = read(cache/"core.json")
    search = read(cache/"search.json")
    if spec["config"] != read(core/"config.json") or (
            spec.get("selection_sha256") != sha(core/"selection.json")) or (
            spec["checkpoint"] != selection["checkpoint_sha256"]):
        raise ValueError("Ranker cache is not bound to this seed's validation-selected Core")
    if spec["manifest_sha"] != sha(cache/"manifest.json") or search["manifest_sha"] != spec["manifest_sha"] or (
            search["core_sha"] != sha(cache/"core.json")):
        raise ValueError("Ranker search cache provenance mismatch")
    return selection


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command",required=True)
    freeze = sub.add_parser("select")
    freeze.add_argument("--training",type=Path,required=True)
    freeze.add_argument("--manifest",type=Path,required=True)
    freeze.add_argument("--out",type=Path,required=True)
    freeze.add_argument("--seed",type=int,required=True)
    args = ap.parse_args()
    print(json.dumps(select(args.training,args.manifest,args.seed,args.out),indent=2))


if __name__ == "__main__":
    main()
