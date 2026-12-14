"""Group complete Coley RankDiff candidate sets for concurrent GPU scoring."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .graph import features


@lru_cache(maxsize=256)
def load_graphs(path):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[name] for name in ("atom", "bond", "neighbor", "edge", "degree", "prior"))


def batches(rows, batch_size, atom_limit, seed=None):
    # Native diff-net sums over every atom. Exact atom-count bucketing avoids
    # adding synthetic atoms whose learned bias could affect the fingerprint.
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["atoms"]].append(r)
    rng = np.random.default_rng(seed)
    all_batches = []
    for n, bucket in buckets.items():
        if seed is not None:
            rng.shuffle(bucket)
        batch = []
        work = 0
        for r in bucket:
            extra = (r["count"] + 1) * n
            if batch and (len(batch) >= batch_size or work + extra > atom_limit):
                all_batches.append(batch)
                batch, work = [], 0
            batch.append(r)
            work += extra
        if batch:
            all_batches.append(batch)
    if seed is not None:
        rng.shuffle(all_batches)
    return all_batches


def pack_batch(cache, rows):
    arrays = [load_graphs(Path(cache) / (r["key"]+".npz")) for r in rows]
    atom = np.concatenate([a[0] for a in arrays])
    degree = np.concatenate([a[4] for a in arrays])
    prior = np.concatenate([a[5] for a in arrays])
    g, n, _ = atom.shape
    bond = np.zeros((g, max(a[1].shape[1] for a in arrays), features.bond_fdim), np.float32)
    neighbor = np.zeros((g,n,features.max_nb,2), np.int32)
    edge = np.zeros_like(neighbor)
    center = np.empty(g, np.int32)
    candidates, groups, targets = [], [], []
    first = 0
    for idx, (r, (at, bo, nei, ed, _, _)) in enumerate(zip(rows, arrays)):
        assert at.shape[0] == r["count"]+1 and at.shape[1] == n
        last = first + len(at)
        bond[first:last, :bo.shape[1]] = bo
        coordinate = np.arange(first,last, dtype=np.int32)[:,None,None]
        neighbor[first:last,:,:,0] = coordinate
        edge[first:last,:,:,0] = coordinate
        neighbor[first:last,:,:,1] = nei
        edge[first:last,:,:,1] = ed
        center[first:last] = first
        if r["target"] is not None:
            targets.append(len(candidates) + r["target"])
        candidates.extend(range(first+1,last))
        groups.extend([idx]*r["count"])
        first = last
    return ((atom, bond, neighbor, edge, degree), prior, center, candidates, groups, targets)


class BatchedRankDiff:
    def __init__(self, tf, hidden, depth, lr):
        from rexgen_direct.rank_diff_wln.models import rcnn_wl_only, wl_diff_net
        from rexgen_direct.rank_diff_wln.nn import linear
        nb = features.max_nb
        self.inputs = [tf.placeholder(tf.float32,[None,None,features.atom_fdim]),
                       tf.placeholder(tf.float32,[None,None,features.bond_fdim]),
                       tf.placeholder(tf.int32,[None,None,nb,2]),tf.placeholder(tf.int32,[None,None,nb,2]),
                       tf.placeholder(tf.int32,[None,None])]
        self.prior = tf.placeholder(tf.float32,[None])
        self.centers, self.candidates, self.group, self.targets = [
            tf.placeholder(tf.int32,[None]) for _ in range(4)]
        with tf.variable_scope("mol_encoder"):
            atoms = rcnn_wl_only(self.inputs, hidden_size=hidden, depth=depth)
        ref_atoms = tf.gather(atoms, self.centers)
        is_candidate = tf.cast(tf.not_equal(tf.range(tf.shape(atoms)[0]), self.centers), tf.float32)[:,None,None]
        differences = atoms - is_candidate * ref_atoms
        with tf.variable_scope("diff_encoder"):
            fp = wl_diff_net(self.inputs, differences, hidden_size=hidden, depth=1)
        fp = tf.nn.relu(linear(tf.gather(fp, self.candidates), hidden, "rex_hidden"))
        self.graph_score = tf.squeeze(linear(fp,1,"score"),axis=1)
        self.score = self.graph_score + self.prior
        max_score = tf.stop_gradient(tf.math.segment_max(self.score, self.group))
        shifted = self.score - tf.gather(max_score, self.group)
        partition = tf.math.segment_sum(tf.exp(shifted), self.group)
        self.loss = tf.reduce_mean(tf.log(partition) - tf.gather(shifted, self.targets))
        opt = tf.train.AdamOptimizer(lr)
        grads, variables = zip(*opt.compute_gradients(self.loss))
        clipped, self.gradient_norm = tf.clip_by_global_norm(grads, 50.)
        self.step = opt.apply_gradients(zip(clipped, variables))
        self.saver = tf.train.Saver(max_to_keep=2,save_relative_paths=True)

    def feed(self, cache, rows):
        inputs, prior, centers, candidate_indices, groups, targets = pack_batch(cache, rows)
        result = dict(zip(self.inputs, inputs))
        result.update({self.prior:prior, self.centers:centers, self.candidates:candidate_indices,
                       self.group:groups})
        if targets:
            if len(targets) != len(rows):
                raise ValueError("Batch contains both labeled and unlabeled candidate sets")
            result[self.targets] = targets
        return result
