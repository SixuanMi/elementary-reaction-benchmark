"""Coley pairwise WLN Core extended with WLDN's six formal-charge actions.

Train with mapped QMER reaction .proc records. Inference consumes one mapped
reactant SMILES per line and emits all non-noop undirected bond actions and all
six signed per-atom charge actions, with their unnormalized model logits.
"""
import argparse
from array import array
from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from rdkit import Chem, RDLogger, rdBase

if __package__:
    from .edits import BOND_ORDERS, CHARGE_DELTAS, parse, parse_label
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from charged.edits import BOND_ORDERS, CHARGE_DELTAS, parse, parse_label

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_COLEY = PROJECT
BOND_INDEX = {v: i for i, v in enumerate(BOND_ORDERS)}
CHARGE_INDEX = {v: i for i, v in enumerate(CHARGE_DELTAS)}


def read_row(line):
    reaction, label = line.split()
    reactants, _, _ = reaction.split(">")
    return reactants, parse_label(label if "/" in label else label + "//")


@dataclass
class Record:
    reactant: str
    feature_smiles: str
    ids: tuple
    orders: dict
    formal_charges: tuple
    symmetry: str = "none"
    symmetry_features: tuple = ()


def symmetry_module():
    return importlib.import_module(f"{__package__ or 'charged'}.symmetry")


def symmetry_dim(mode):
    if mode == "none":
        return 0
    if mode == "canonical":
        return symmetry_module().FEATURE_DIM
    raise ValueError(f"Unknown Core symmetry mode: {mode}")


def prepare(reactant, symmetry="none"):
    if not reactant or ">" in reactant or any(c.isspace() for c in reactant):
        raise ValueError("Expected one mapped reactant SMILES per line")
    mol = parse(reactant)
    ids = tuple(sorted(a.GetAtomMapNum() for a in mol.GetAtoms()))
    if not ids or ids[0] < 1 or len(set(ids)) != len(ids):
        raise ValueError("Reactant requires unique positive atom maps")
    orders = {}
    for b in mol.GetBonds():
        pair = tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
        orders[pair] = b.GetBondTypeAsDouble()
    charge_by_id = {a.GetAtomMapNum(): a.GetFormalCharge() for a in mol.GetAtoms()}
    feature_smiles = reactant
    if ids != tuple(range(1, len(ids) + 1)):
        # WLDN's feature packer indexes by map - 1. Preserve the caller's IDs
        # in predictions and labels while supplying a dense private feature map.
        positions = {n: i for i, n in enumerate(ids, 1)}
        for a in mol.GetAtoms():
            a.SetAtomMapNum(positions[a.GetAtomMapNum()])
        feature_smiles = Chem.MolToSmiles(mol, canonical=False)
    positional = ()
    if symmetry_dim(symmetry):
        # The layout is computed on R before reading any target edit.
        layout = symmetry_module().describe(reactant)
        positional = tuple(layout.features[i] for i in ids)
    return Record(reactant, feature_smiles, ids, orders, tuple(charge_by_id[i] for i in ids),
                  symmetry, positional)


def training_edits(record, raw):
    if record.symmetry == "none":
        return raw
    return symmetry_module().canonical_edits(record.reactant, raw)


def packed_inputs(records):
    from rexgen_direct.core_wln_global import ioutils_direct as io
    from rexgen_direct.core_wln_global import mol_graph as mg

    smiles = [r.feature_smiles for r in records]
    features = list(mg.smiles2graph_list(smiles, idxfunc=lambda a: a.GetAtomMapNum() - 1))
    # Original 82 Coley features, then the reference nine formal-charge bits.
    # The reference one-hot encoder maps out-of-vocabulary states to its last bit.
    charge_features = np.zeros((*features[0].shape[:2], 9), np.float32)
    for row, record in enumerate(records):
        for atom, charge in enumerate(record.formal_charges):
            charge_features[row, atom, charge + 4 if -4 <= charge <= 4 else 8] = 1
    features[0] = np.concatenate((features[0], charge_features), axis=-1)
    binary = io.get_feature_batch(smiles)
    mode = records[0].symmetry
    if any(r.symmetry != mode for r in records):
        raise ValueError("A Core batch cannot mix symmetry modes")
    dim = symmetry_dim(mode)
    if dim:
        node = np.zeros((*features[0].shape[:2], dim), np.float32)
        pair = np.zeros((*binary.shape[:3], 2 * dim), np.float32)
        for row, record in enumerate(records):
            site = np.asarray(record.symmetry_features, dtype=np.float32)
            n = len(site)
            node[row, :n] = site
            left, right = site[:, None, :], site[None, :, :]
            # First channel is a unique canonical position. Preserve endpoint
            # identity for cross-orbit pairs and keep the representation symmetric.
            first = left[:, :, :1] < right[:, :, :1]
            pair[row, :n, :n] = np.concatenate((np.where(first, left, right), np.where(first, right, left)), axis=-1)
            pair[row, np.arange(n), np.arange(n)] = 0
        features[0] = np.concatenate((features[0], node), axis=-1)
        binary = np.concatenate((binary, pair), axis=-1)
    return [np.asarray(t, dtype=d) for t, d in zip((*features, binary),
            (np.float32, np.float32, np.int32, np.int32, np.int32, np.float32, np.float32))]


def targets(records, edits):
    """Mask padding and the bond diagonal; include both directions as in WLDN."""
    n = max(len(r.ids) for r in records)
    b = np.full((len(records), n, n, len(BOND_ORDERS)), -1, np.float32)
    q = np.full((len(records), n, len(CHARGE_DELTAS)), -1, np.float32)
    for row, (r, e) in enumerate(zip(records, edits)):
        size = len(r.ids)
        pos = {atom: i for i, atom in enumerate(r.ids)}
        b[row, :size, :size] = 0
        idx = np.arange(size)
        b[row, idx, idx] = -1
        q[row, :size] = 0
        for first, second, order in e.bonds:
            i, j = pos[first], pos[second]
            if order == r.orders.get((first, second), 0.):
                raise ValueError("No-op gold bond edit")
            b[row, i, j, BOND_INDEX[order]] = b[row, j, i, BOND_INDEX[order]] = 1
        for atom, delta in e.charges:
            q[row, pos[atom], CHARGE_INDEX[delta]] = 1
    return b, q


def make_graph(hidden, depth, seed, training, include_atom_inputs=True, symmetry="none"):
    import tensorflow.compat.v1 as tf
    from rexgen_direct.core_wln_global import ioutils_direct as io
    from rexgen_direct.core_wln_global import mol_graph as mg
    from rexgen_direct.core_wln_global.models import rcnn_wl_last
    from rexgen_direct.core_wln_global.nn import linearND

    tf.set_random_seed(seed)
    if (mg.atom_fdim, mg.bond_fdim, io.binary_fdim) != (82, 6, 10):
        raise ValueError("Expected upstream Coley features with dimensions 82, 6, 10")
    dim = symmetry_dim(symmetry)
    inputs = [
        tf.placeholder(tf.float32, [None, None, mg.atom_fdim + 9 + dim], name="atoms"),
        tf.placeholder(tf.float32, [None, None, mg.bond_fdim], name="bonds"),
        tf.placeholder(tf.int32, [None, None, mg.max_nb, 2], name="atom_neighbors"),
        tf.placeholder(tf.int32, [None, None, mg.max_nb, 2], name="bond_neighbors"),
        tf.placeholder(tf.int32, [None, None], name="degrees"),
        tf.placeholder(tf.float32, [None, None], name="node_mask"),
        tf.placeholder(tf.float32, [None, None, None, io.binary_fdim + 2 * dim], name="pair_features"),
    ]
    batch = tf.shape(inputs[0])[0]
    with tf.variable_scope("encoder"):
        atoms, _ = rcnn_wl_last((*inputs[:5], inputs[5][..., None]), batch, hidden, depth)
    binary = inputs[-1]
    bond_atoms = atoms
    if dim:
        # A WLN kernel alone is zero on isolated atoms. This direct path gives
        # even disconnected atom pairs access to endpoint chemistry and position.
        bond_atoms += linearND(inputs[0], hidden, "symmetry_site_feature", init_bias=None)
    neighbors = bond_atoms[:, None, :, :]
    pairs = neighbors + bond_atoms[:, :, None, :]
    att = tf.nn.relu(linearND(pairs, hidden, "att_atom_feature", init_bias=None)
                     + linearND(binary, hidden, "att_bin_feature"))
    ctx = tf.reduce_sum(tf.sigmoid(linearND(att, 1, "att_scores")) * neighbors, axis=2)
    pair_ctx = ctx[:, None, :, :] + ctx[:, :, None, :]
    pair_hidden = tf.nn.relu(linearND(pairs, hidden, "atom_feature", init_bias=None)
                             + linearND(binary, hidden, "bin_feature", init_bias=None)
                             + linearND(pair_ctx, hidden, "ctx_feature"))
    bond_logits = linearND(pair_hidden, len(BOND_ORDERS), "scores")
    # Coley's multiplicative kernel vanishes at degree zero. The atom input
    # carries element and initial charge even when there are no neighbors.
    charge_input = tf.concat([atoms, inputs[0]], axis=-1) if include_atom_inputs else atoms
    charge_logits = linearND(charge_input, len(CHARGE_DELTAS), "charge_scores")
    graph = dict(inputs=inputs, atoms=atoms, logits=(bond_logits, charge_logits))
    if not training:
        return graph
    labels = [tf.placeholder(tf.float32, x.shape) for x in graph["logits"]]
    losses = []
    for y, x in zip(labels, graph["logits"]):
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.maximum(0., y), logits=x)
        losses.append(tf.reduce_sum(bce * tf.cast(y >= 0., tf.float32)) / tf.cast(batch, tf.float32))
    lr = tf.placeholder(tf.float32, [])
    adam = tf.train.AdamOptimizer(lr)
    pairs = [(g, v) for g, v in adam.compute_gradients(sum(losses)) if g is not None]
    grads, variables = zip(*pairs)
    clipped, norm = tf.clip_by_global_norm(grads, 5.)
    qvars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope="charge_scores/")
    encoder = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope="encoder/")
    graph.update(labels=labels, losses=losses, lr=lr, qvars=qvars,
                 qnorm=tf.global_norm(tf.gradients(losses[1], qvars)),
                 qencoder_norm=tf.global_norm(tf.gradients(losses[1], encoder)),
                 norm=norm, update=adam.apply_gradients(zip(clipped, variables)))
    return graph


def predictions(records, scores):
    bonds, charges = scores
    if not all(np.isfinite(x).all() for x in scores):
        raise ValueError("Core returned nonfinite logits")
    for row, rec in enumerate(records):
        bonds_out, charges_out = [], []
        for i, a in enumerate(rec.ids):
            for k, delta in enumerate(CHARGE_DELTAS):
                charges_out.append([a, delta, float(charges[row, i, k])])
            for j in range(i + 1, len(rec.ids)):
                other = rec.ids[j]
                previous = rec.orders.get((a, other), 0.)
                for k, order in enumerate(BOND_ORDERS):
                    if order != previous:
                        bonds_out.append([a, other, order, float(bonds[row, i, j, k])])
        for actions in (bonds_out, charges_out):
            actions.sort(key=lambda x: -x[-1])
        output = {"reactant": rec.reactant, "bonds": bonds_out, "charges": charges_out}
        if rec.symmetry != "none":
            output["symmetry"] = rec.symmetry
        yield output


def index_rows(stream):
    offsets = array("Q")
    digest = hashlib.sha256()
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        digest.update(line)
        if not line.strip():
            raise ValueError(f"Blank training record at byte {start}")
        offsets.append(start)
    if not offsets:
        raise ValueError("Empty training set")
    return offsets, digest.hexdigest()


def epoch_batches(count, batch_size, seed):
    rng = np.random.default_rng(seed)
    while True:
        shuffled = rng.permutation(count)
        for idx in range(0, count, batch_size):
            yield shuffled[idx:idx + batch_size]


def tf_session(tf):
    options = tf.ConfigProto()
    options.gpu_options.allow_growth = True
    return tf.Session(config=options)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def model_config(hidden, depth, seed, symmetry, tf_version):
    dim = symmetry_dim(symmetry)
    return {"hidden": hidden, "depth": depth, "seed": seed, "symmetry": symmetry,
                "atom_features": "Coley 82 plus 9 reference formal-charge bits",
                "symmetry_feature_dim": dim, "symmetry_pair_channels": 2 * dim,
                "charge_head_input": "shared_kernel_and_atom_features",
                "atom_dim": 91 + dim, "bond_dim": 6, "pair_dim": 10 + 2 * dim,
                "bond_orders": BOND_ORDERS, "charge_deltas": CHARGE_DELTAS,
                "rdkit": rdBase.rdkitVersion, "tensorflow": tf_version}


def train(args, tf):
    settings = model_config(args.hidden, args.depth, args.seed, args.symmetry, tf.__version__)
    graph = make_graph(args.hidden, args.depth, args.seed, True, symmetry=args.symmetry)
    saver = tf.train.Saver(save_relative_paths=True)
    args.model_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.model_dir / "config.json", settings)
    maxima = np.zeros(3)
    positives = np.zeros(2, dtype=np.int64)
    seen = 0
    canonicalized = 0
    with args.train.open("rb") as source, tf_session(tf) as session:
        offsets, data_sha = index_rows(source)
        batches = epoch_batches(len(offsets), args.batch, args.seed)
        session.run(tf.global_variables_initializer())
        initial = session.run(graph["qvars"])
        for step in range(1, args.steps + 1):
            rows = []
            for row_id in next(batches):
                source.seek(offsets[row_id])
                rows.append(read_row(source.readline().decode()))
            records = [prepare(r, args.symmetry) for r, _ in rows]
            edits = [training_edits(rec, e) for rec, (_, e) in zip(records, rows)]
            canonicalized += sum(e != raw for e, (_, raw) in zip(edits, rows))
            feed = dict(zip(graph["inputs"], packed_inputs(records)))
            feed.update(zip(graph["labels"], targets(records, edits)))
            feed[graph["lr"]] = args.lr * 0.9 ** ((step - 1) // 10000)
            _, loss, norms = session.run([graph["update"], graph["losses"],
                      [graph[k] for k in ("norm", "qnorm", "qencoder_norm")]], feed)
            if not np.isfinite(list(loss) + list(norms)).all():
                raise ValueError(f"Nonfinite training result at update {step}")
            maxima = np.maximum(maxima, norms)
            seen += len(rows)
            positives += [sum(len(e.bonds) for e in edits), sum(len(e.charges) for e in edits)]
            if step == 1 or step % 50 == 0 or step == args.steps:
                print(f"step={step} rows={seen} bond_bce={loss[0]:.5g} charge_bce={loss[1]:.5g} "
                      f"charge_grad_norm={norms[1]:.5g}", flush=True)
        prefix = saver.save(session, str(args.model_dir / "model"), global_step=args.steps)
        final = session.run(graph["qvars"])
        audit_feed = dict(zip(graph["inputs"], packed_inputs(records[:1])))
        before = session.run(graph["logits"], audit_feed)
    delta = {v.name: float(np.linalg.norm(a - b)) for v, a, b in zip(graph["qvars"], initial, final)}
    if not np.isfinite(list(delta.values())).all() or not max(delta.values()) or not maxima[1]:
        raise ValueError("Charge-specific training did not yield a finite nonzero parameter update")
    with tf_session(tf) as restored:
        saver.restore(restored, prefix)
        after = restored.run(graph["logits"], audit_feed)
        identical = all(np.array_equal(x, y) for x, y in zip(final, restored.run(graph["qvars"])))
        errors = [float(np.max(np.abs(x - y))) for x, y in zip(before, after)]
        if not identical or not all(np.allclose(x, y, rtol=1e-5, atol=1e-6) for x, y in zip(before, after)):
            raise ValueError("Restored Core failed parameter/logit comparison")
        probe = prepare("[Na+:1].[Cl-:2]", args.symmetry)
        kernels, q_probe = restored.run(
            (graph["atoms"], graph["logits"][1]), dict(zip(graph["inputs"], packed_inputs([probe]))))
        isolated_kernel_norm = float(np.max(np.abs(kernels)))
        isolated_charge_gap = float(np.max(np.abs(q_probe[0, 0] - q_probe[0, 1])))
        if isolated_kernel_norm != 0 or not np.isfinite(isolated_charge_gap) or isolated_charge_gap == 0:
            raise ValueError("Isolated species failed the restored charge-head check")
    write_json(args.model_dir / "training.json", {
        "steps": args.steps, "batch": args.batch, "training_file": str(args.train.resolve()),
        "symmetry": args.symmetry, "examples_with_relabelled_joint_edits": canonicalized,
        "train_sha256": data_sha, "train_rows": len(offsets), "examples_seen": seen,
        "bond_positives_seen": int(positives[0]), "charge_positives_seen": int(positives[1]),
        "loss": "unweighted masked sigmoid BCE sum/actual batch, ordered pairs plus per-atom signed deltas",
        "final_bond_loss": float(loss[0]), "final_charge_loss": float(loss[1]),
        "max_joint_gradient_norm": float(maxima[0]), "max_charge_head_gradient_norm": float(maxima[1]),
        "max_charge_loss_to_encoder_gradient_norm": float(maxima[2]), "charge_parameter_update_l2": delta,
        "checkpoint": Path(prefix).name, "restored_charge_parameters_exact": identical,
        "restore_max_abs_logit_error_bond_charge": errors,
        "isolated_ion_probe": {"reactant": probe.reactant, "max_abs_kernel": isolated_kernel_norm,
                               "max_abs_charge_logit_difference": isolated_charge_gap},
    })


def infer(args, tf):
    config = json.loads((args.model_dir / "config.json").read_text())
    symmetry = config.get("symmetry", "none")
    graph = make_graph(config["hidden"], config["depth"], config["seed"], False,
                       include_atom_inputs=config.get("charge_head_input") == "shared_kernel_and_atom_features",
                       symmetry=symmetry)
    prefix = tf.train.latest_checkpoint(str(args.model_dir))
    if not prefix:
        raise ValueError(f"No Core checkpoint in {args.model_dir}")
    saver = tf.train.Saver()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dst = Path(temp) / "predictions.jsonl"
        with tf_session(tf) as session, args.reactants.open() as src, dst.open("w") as out:
            saver.restore(session, prefix)
            from itertools import islice
            while lines := list(islice(src, args.batch)):
                records = [prepare(line.strip(), symmetry) for line in lines]
                scores = session.run(graph["logits"], dict(zip(graph["inputs"], packed_inputs(records))))
                for result in predictions(records, scores):
                    print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=out)
        os.link(dst, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--train", type=Path, required=True)
    train_parser.add_argument("--hidden", type=int, default=300)
    train_parser.add_argument("--depth", type=int, default=3)
    train_parser.add_argument("--steps", type=int, default=140000)
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--symmetry", choices=("none", "canonical"), default="none")
    infer_parser = sub.add_parser("infer")
    infer_parser.add_argument("--reactants", type=Path, required=True)
    infer_parser.add_argument("--output", type=Path, required=True)
    for cmd in (train_parser, infer_parser):
        cmd.add_argument("--model-dir", type=Path, required=True)
        cmd.add_argument("--batch", type=int, default=20)
    args = parser.parse_args()
    # Upstream atom features call an RDKit API that emits a warning per atom.
    RDLogger.DisableLog("rdApp.warning")
    if args.batch < 1 or (args.command == "train" and (
            min(args.steps, args.depth, args.hidden) < 1 or not 0 < args.lr < float("inf"))):
        parser.error("batch, steps, hidden, depth, learning rate must be positive")
    sys.path.insert(0, os.environ.get("COLEY_RUNTIME", str(DEFAULT_COLEY)))
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    if args.command == "train":
        train(args, tf)
    else:
        infer(args, tf)


if __name__ == "__main__":
    main()
