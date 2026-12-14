"""Train and run Coley's WL difference ranker on explicit-H, bond/charge hypotheses."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import chain, zip_longest
import json
import math
from pathlib import Path

import numpy as np
from rdkit import rdBase

from .edits import Edits, decode, direct_edit, identity, parse, parse_label
from .search import variations


@dataclass
class Candidate:
    edits: Edits
    mol: object
    product: str
    bond_logit_sum: float
    charge_logit_sum: float
    lambda_q: float

    @property
    def prior(self):
        return self.bond_logit_sum + self.lambda_q * self.charge_logit_sum


def scored_actions(rows):
    scores = {}
    for *action, score in rows:
        key = tuple(action)
        if key in scores or not math.isfinite(score):
            raise ValueError(f"Repeated or nonfinite action {key}")
        scores[key] = score
    return scores


class CandidatePool:
    def __init__(self, prediction, budget, lambda_q=1.):
        if not math.isfinite(lambda_q):
            raise ValueError("lambda_q must be finite")
        self.lambda_q = lambda_q
        self.reactant = parse(prediction["reactant"])
        self.bs = scored_actions(prediction["bonds"])
        self.qs = scored_actions(prediction["charges"])
        self.bs = dict(sorted(self.bs.items(), key=lambda item: (-item[1], item[0])))
        self.qs = dict(sorted(self.qs.items(), key=lambda item: (-item[1], item[0])))
        self.b_floor = min(0., min(self.bs.values(), default=0.)) - 1.
        self.q_floor = min(0., min(self.qs.values(), default=0.)) - 1.
        self.direct = direct_edit(prediction["bonds"], prediction["charges"])
        self.candidates = []
        self.direct_key = None
        self.direct_error = None
        self.invalid = 0
        self.invalid_reasons = Counter()
        self.attempted = 0
        self.budget = budget
        self.native_stats = {"ncore": 16, "kmax": 15, "valid_bond_sets": 0, "max_bonds": 0, "error": None}
        seen_edits = set()
        seen_products = set()
        options = variations(self.direct, self.bs, self.qs, self.reactant, prediction["reactant"], self.native_stats)
        # Keep the actual direct proposal as the representative if a different
        # mapped edit achieves the same product identity later in the search.
        for edit in chain((self.direct,), options):
            if edit in seen_edits:
                continue
            seen_edits.add(edit)
            self.attempted += 1
            try:
                # Candidate search deliberately tries unphysical edits. Keep their
                # exceptions for diagnostics without printing each RDKit message.
                with rdBase.BlockLogs():
                    candidate = self.make_candidate(edit)
            except (ValueError, RuntimeError, KeyError) as exc:
                self.invalid += 1
                self.invalid_reasons[f"{type(exc).__name__}: {exc}"] += 1
                if edit == self.direct:
                    self.direct_error = str(exc)
            else:
                if edit == self.direct:
                    self.direct_key = candidate.product
                if candidate.product not in seen_products:
                    seen_products.add(candidate.product)
                    self.candidates.append(candidate)
            if len(self.candidates) >= budget or self.attempted >= max(96, 12 * budget):
                break
        if not self.candidates:
            raise ValueError("Neither the direct candidate nor the identity fallback could be decoded")

    def logit_sums(self, edit):
        bonds = sum((self.bs.get(b, self.b_floor) for b in edit.bonds), 0.)
        charges = sum((self.qs.get(q, self.q_floor) for q in edit.charges), 0.)
        return bonds, charges

    def make_candidate(self, edit):
        mol = decode(self.reactant, edit)
        bonds, charges = self.logit_sums(edit)
        return Candidate(edit, mol, identity(mol), bonds, charges, self.lambda_q)

    def training_target(self, gold, target_product):
        # Resolve equality in full product space; do not penalize alternative
        # map assignments that reach the same product.
        candidate = self.make_candidate(gold)
        if candidate.product != identity(target_product):
            raise ValueError("Gold bond/charge edits fail to regenerate the training product")
        for i, native in enumerate(self.candidates):
            if native.product == candidate.product:
                return i, False
        if len(self.candidates) == self.budget:
            self.candidates.pop()
        self.candidates.append(candidate)
        return len(self.candidates) - 1, True


def training_rows(proposals, labels):
    with proposals.open() as pf, labels.open() as lf:
        for n, (p, l) in enumerate(zip_longest(pf, lf), 1):
            if p is None or l is None:
                raise ValueError("Proposal and label counts differ")
            prediction = json.loads(p)
            reaction, bqh = l.split()
            reactant, _, target = reaction.split(">")
            if prediction["reactant"] != reactant:
                raise ValueError(f"Proposal/label reactant mismatch at row {n}")
            gold = parse_label(bqh)
            if prediction.get("symmetry") == "canonical":
                from .symmetry import canonical_edits
                gold = canonical_edits(reactant, gold)
            yield prediction, gold, target


def train(args, tf, model, session):
    prefix = str(args.checkpoint)
    if Path(prefix + ".index").exists() or Path(prefix + ".train.json").exists():
        raise FileExistsError(prefix)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    session.run(tf.global_variables_initializer())
    counters = Counter()
    invalid_reasons = Counter()
    grad_sum = loss_sum = 0.
    for epoch in range(args.epochs):
        for prediction, gold, target in training_rows(args.proposals, args.labels):
            pool = CandidatePool(prediction, args.budget, args.lambda_q)
            invalid_reasons.update(pool.invalid_reasons)
            index, injected = pool.training_target(gold, target)
            feed = model.feed(pool.reactant, pool.candidates)
            feed[model.target] = index
            _, loss, norm = session.run([model.step, model.loss, model.gradient_norm], feed)
            if not all(map(math.isfinite, (loss, norm))):
                raise ValueError("Nonfinite Rank-Diff training state")
            loss_sum += float(loss)
            grad_sum += float(norm)
            counters.update(rows=1, updates=1, gold_injected=int(injected),
                            multiclass_rows=int(len(pool.candidates) > 1),
                            single_class_rows=int(len(pool.candidates) == 1),
                            nonzero_grad_rows=int(norm > 0), charge_labeled_rows=int(bool(gold.charges)),
                            valid_direct_rows=int(pool.direct_key is not None),
                            native_errors=int(pool.native_stats["error"] is not None),
                            native_multibond_rows=int(pool.native_stats["max_bonds"] >= 3))
            if args.max_steps and counters["updates"] >= args.max_steps:
                break
        if args.max_steps and counters["updates"] >= args.max_steps:
            break
    if not counters["rows"]:
        raise ValueError("Empty training data")
    model.saver.save(session, prefix)
    reader = tf.train.load_checkpoint(prefix)
    slots = [n for n in reader.get_variable_to_shape_map() if n.endswith("/Adam")]
    active_slots = sum(np.any(reader.get_tensor(n) != 0) for n in slots)
    metadata = dict(hidden=args.hidden, depth=args.depth, budget=args.budget, learning_rate=args.lr,
                    seed=args.seed, lambda_q=args.lambda_q, optimizer="Adam", **dict(counters), adam_slots=len(slots),
                    nonzero_adam_slots=int(active_slots), invalid_candidates=sum(invalid_reasons.values()),
                    invalid_reasons=dict(invalid_reasons), mean_loss=loss_sum/counters["rows"],
                    mean_gradient_norm=grad_sum/counters["rows"])
    Path(prefix + ".train.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "invalid_reasons"}))


def rank_prediction(prediction, budget, top_k, model, session, lambda_q=1.):
    pool = CandidatePool(prediction, budget, lambda_q)
    scores, learned = session.run((model.score, model.graph_score), model.feed(pool.reactant, pool.candidates))
    priors = np.asarray([candidate.prior for candidate in pool.candidates], dtype=np.float32)
    if not all(np.all(np.isfinite(arr)) for arr in (scores, learned, priors)):
        raise ValueError("Nonfinite Rank-Diff scores")
    if not np.array_equal(scores, learned + priors):
        raise ValueError("Rank-Diff total differs from its graph score and weighted Core logits")
    ranked = []
    b, q = pool.logit_sums(pool.direct)
    direct = dict(**pool.direct.as_dict(), product=None, rank=None, score=None, graph_score=None,
                  prior=b + lambda_q*q, bond_logit_sum=b, charge_logit_sum=q, lambda_q=lambda_q,
                  error=pool.direct_error)
    for rank, index in enumerate(np.argsort(-scores, kind="stable"), 1):
        c = pool.candidates[index]
        item = dict(rank=rank, score=float(scores[index]), graph_score=float(learned[index]), prior=c.prior,
                    bond_logit_sum=c.bond_logit_sum, charge_logit_sum=c.charge_logit_sum, lambda_q=c.lambda_q,
                    product=c.product, **c.edits.as_dict())
        if c.edits == pool.direct:
            direct = dict(**item, error=None)
        if rank <= top_k:
            ranked.append(item)
    return dict(reactant=prediction["reactant"], candidates=ranked, direct=direct,
                attempted=pool.attempted, invalid=pool.invalid, unique_valid=len(scores),
                invalid_reasons=dict(pool.invalid_reasons), native_enumeration=pool.native_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("--labels", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--max-steps", type=int, default=0)
    fit.add_argument("--hidden", type=int, default=500)
    fit.add_argument("--depth", type=int, default=3)
    fit.add_argument("--lr", type=float, default=.001)
    fit.add_argument("--seed", type=int, default=2026)
    fit.add_argument("--lambda-q", type=float, default=1., help="weight of the charge-logit sum (default 1)")
    predict = modes.add_parser("infer")
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--top-k", type=int, default=10)
    predict.add_argument("--lambda-q", type=float, help="override checkpoint charge weight (legacy default 1)")
    for mode in (fit, predict):
        mode.add_argument("--proposals", type=Path, required=True)
        mode.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--budget", type=int, default=150, help="maximum distinct training candidates (default 150)")
    predict.add_argument("--budget", type=int, default=1500, help="maximum distinct inference candidates (default 1500)")
    args = parser.parse_args()
    rdBase.DisableLog("rdApp.warning")  # Coley feature extraction calls deprecated RDKit getters.
    if args.budget < 3:
        parser.error("--budget must allow direct, identity and training gold (>=3)")
    if args.mode == "train":
        if min(args.hidden, args.depth, args.epochs) < 1 or args.max_steps < 0 or args.lr <= 0:
            parser.error("Invalid training parameters")
        hidden, depth, lr, seed = args.hidden, args.depth, args.lr, args.seed
    else:
        if args.top_k <= 0:
            parser.error("--top-k must be positive")
        meta = json.loads(Path(str(args.checkpoint) + ".train.json").read_text())
        hidden, depth, lr, seed = (meta[k] for k in ("hidden", "depth", "learning_rate", "seed"))
        if args.lambda_q is None:
            args.lambda_q = meta.get("lambda_q", 1.)
    if not math.isfinite(args.lambda_q):
        parser.error("--lambda-q must be finite")
    import tensorflow.compat.v1 as tf
    from .graph import RankDiff

    tf.disable_v2_behavior()
    tf.set_random_seed(seed)
    model = RankDiff(hidden, depth, lr)
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as session:
        if args.mode == "train":
            train(args, tf, model, session)
        else:
            model.saver.restore(session, str(args.checkpoint))
            with args.proposals.open() as source, args.output.open("x") as out:
                for line in source:
                    prediction = rank_prediction(json.loads(line), args.budget, args.top_k, model, session, args.lambda_q)
                    out.write(json.dumps(prediction, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
