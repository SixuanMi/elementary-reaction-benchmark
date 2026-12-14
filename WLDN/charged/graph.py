"""Coley Rank-Diff WLN with map-aligned, independently rebuilt candidate graphs."""

import numpy as np
from rexgen_direct.rank_diff_wln import mol_graph_direct_useScores as features


def pack_graphs(mols):
    """Use the same map index for each atom in every graph, including explicit H."""
    n_atoms = mols[0].GetNumAtoms()
    maps = sorted(a.GetAtomMapNum() for a in mols[0].GetAtoms())
    positions = {key: index for index, key in enumerate(maps)}
    n_graphs = len(mols)
    n_bonds = max(1, max(m.GetNumBonds() for m in mols))
    nbs = features.max_nb
    atom = np.zeros((n_graphs, n_atoms, features.atom_fdim), np.float32)
    bond = np.zeros((n_graphs, n_bonds, features.bond_fdim), np.float32)
    atom_nb = np.zeros((n_graphs, n_atoms, nbs, 2), np.int32)
    bond_nb = np.zeros_like(atom_nb)
    degree = np.zeros((n_graphs, n_atoms), np.int32)
    for g, mol in enumerate(mols):
        if sorted(a.GetAtomMapNum() for a in mol.GetAtoms()) != maps or len(positions) != n_atoms:
            raise ValueError("Candidate changed map inventory or atom maps are repeated")
        for a in mol.GetAtoms():
            i = positions[a.GetAtomMapNum()]
            atom[g, i] = features.atom_features(a)
            charge = a.GetFormalCharge()
            if abs(charge) > 3:
                # Coley's seven channels are one-hot for -3..+3. Its upstream
                # unknown bucket aliases any other value to +3. Preserve the
                # seven original encodings and distinguish outside values by
                # sign and magnitude on the corresponding boundary channel.
                offset = len(features.elem_list)
                atom[g, i, offset:offset+7] = 0.
                atom[g, i, offset + (6 if charge > 0 else 0)] = abs(charge) - 2
        for edge in mol.GetBonds():
            b = edge.GetIdx()
            bond[g, b] = features.bond_features(edge)
            i = positions[edge.GetBeginAtom().GetAtomMapNum()]
            j = positions[edge.GetEndAtom().GetAtomMapNum()]
            for src, dst in ((i, j), (j, i)):
                d = degree[g, src]
                if d >= nbs:
                    raise ValueError(f"Map {maps[src]} exceeds Coley max_nb={nbs}")
                atom_nb[g, src, d] = (g, dst)
                bond_nb[g, src, d] = (g, b)
                degree[g, src] += 1
    return atom, bond, atom_nb, bond_nb, degree


class RankDiff:
    """Native Coley WL modules, joint Core logit prior, single-reaction Adam."""

    def __init__(self, hidden, depth, learning_rate):
        import tensorflow.compat.v1 as tf
        from rexgen_direct.rank_diff_wln.models import rcnn_wl_only, wl_diff_net
        from rexgen_direct.rank_diff_wln.nn import linear

        nb = features.max_nb
        self.inputs = [
            tf.placeholder(tf.float32, [None, None, features.atom_fdim]),
            tf.placeholder(tf.float32, [None, None, features.bond_fdim]),
            tf.placeholder(tf.int32, [None, None, nb, 2]),
            tf.placeholder(tf.int32, [None, None, nb, 2]),
            tf.placeholder(tf.int32, [None, None]),
        ]
        self.prior = tf.placeholder(tf.float32, [None])
        self.target = tf.placeholder(tf.int32, [])
        with tf.variable_scope("mol_encoder"):
            atoms = rcnn_wl_only(self.inputs, hidden_size=hidden, depth=depth)
        differences = tf.concat([atoms[:1], atoms[1:] - atoms[:1]], axis=0)
        with tf.variable_scope("diff_encoder"):
            fp = wl_diff_net(self.inputs, differences, hidden_size=hidden, depth=1)
        fp = tf.nn.relu(linear(fp[1:], hidden, "rex_hidden"))
        self.graph_score = tf.squeeze(linear(fp, 1, "score"), axis=1)
        self.score = self.graph_score + self.prior
        self.loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=self.target, logits=self.score)
        optim = tf.train.AdamOptimizer(learning_rate)
        grads, variables = zip(*optim.compute_gradients(self.loss))
        clipped, self.gradient_norm = tf.clip_by_global_norm(grads, 50.0)
        self.step = optim.apply_gradients(zip(clipped, variables))
        self.saver = tf.train.Saver()

    def feed(self, reactant, candidates):
        mols = [reactant] + [candidate.mol for candidate in candidates]
        feed = dict(zip(self.inputs, pack_graphs(mols)))
        feed[self.prior] = [candidate.prior for candidate in candidates]
        return feed
