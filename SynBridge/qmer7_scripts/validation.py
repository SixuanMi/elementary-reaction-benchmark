"""Freeze validation inputs, preserve every raw draw, and score the final checkpoint."""
from collections import Counter
import gzip
import hashlib
import json

import torch
from qmer import WORK, batch, decode, source

RUN = WORK / "epoch1_s42_b128_20261124"
SUBSET = RUN / "val1024.inputs.jsonl"
SEED = 42
BATCH = 128


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def prepare():
    path = WORK / "eval_v1/val.inputs.jsonl.gz"
    assert digest(path) == "5e88ccf154b62f6802e8cc8fe5db23b19c45c13ab4d381cc8ca4339ad7f372ac"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len({r["R_id"] for r in rows}) == 74041
    rows.sort(key=lambda r: hashlib.sha256(f"42/{r['R_id']}".encode()).digest())
    content = "".join(json.dumps(r) + "\n" for r in rows[:1024])
    if SUBSET.exists():
        assert SUBSET.read_text() == content
    else:
        tmp = SUBSET.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(SUBSET)
    return digest(SUBSET)


def summarize(draws, gold):
    assert len(draws) == len(gold) and set(draws) == set(gold)
    valid = unique = total = labels = 0
    sums = {k: [0, 0, 0.] for k in (1, 5, 10)}
    for rid, values in draws.items():
        assert len(values) == 10
        counts = Counter(p for p in values if p is not None)
        ranked = [p for p, n in counts.most_common()]
        ref = gold[rid]
        assert ref
        valid += sum(counts.values())
        unique += len(ranked)
        total += len(values)
        labels += len(ref)
        for k, accu in sums.items():
            n = len(ref.intersection(ranked[:k]))
            accu[0] += n
            accu[1] += int(n > 0)
            accu[2] += n / len(ref)
    return dict(queries=len(draws), draws=total, labels=labels, valid=valid, invalid=total-valid,
                valid_fraction=valid/total, unique_query_product_pairs=unique, mean_unique=unique/len(draws),
                metrics={k:dict(micro_recall=n/labels, query_hit=h/len(draws), macro_recall=m/len(draws))
                         for k,(n,h,m) in sums.items()})


def evaluate(model):
    rows = [json.loads(line) for line in SUBSET.read_text().splitlines()]
    inputs = [source(r["R"]) for r in rows]
    draws = {r["R_id"]: [] for r in rows}
    model.eval()
    with torch.inference_mode():
        for rep in range(10):
            torch.manual_seed(SEED + rep)
            for start in range(0, len(rows), BATCH):
                data = {k:v.cuda() for k,v in batch(inputs[start:start+BATCH]).items()}
                assert not any(k.startswith("product_") for k in data)
                pred = model.sample(data, sample_steps=100, mode="forward")
                fields = [pred[k].cpu() for k in ("elements","masks","bonds","aromas","charges")]
                for j, args in enumerate(zip(*fields, strict=True)):
                    draws[rows[start+j]["R_id"]].append(decode(*args))
            print("validation draws", (rep+1)*len(rows), flush=True)
    out = RUN / "val1024.draws.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for rid, values in draws.items():
            f.write(json.dumps(dict(R_id=rid, draws=values)) + "\n")
    tmp.replace(out)
    path = WORK / "eval_v1/val.gold.jsonl.gz"
    assert digest(path) == "210c8a280da683db736bf4926e4ba773d057b998a22619231db2688ad1969880"
    with gzip.open(path, "rt") as f:
        gold = {r["R_id"]:set(r["products"]) for r in map(json.loads,f) if r["R_id"] in draws}
    stats = summarize(draws,gold)
    assert stats["queries"] == 1024 and stats["draws"] == 10240
    stats.update(subset_sha256=digest(SUBSET), predictions_sha256=digest(out),
                 ranking="frequency among 10 raw draws, ties resolved by first occurrence")
    save_json(RUN/"validation.json",stats)
    return stats
