"""Native MEGAN sparse cache format plus a strict release gate."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from src.feat.megan_graph import MeganTrainingSamplesFeaturizer
from src.split.basic_splits import DefaultSplit


def cache_config():
    path = os.environ.get('QMER_CACHE_CONFIG')
    if not path:
        raise RuntimeError('QMER_CACHE_CONFIG must identify a frozen cache manifest')
    config = json.loads(Path(path).read_text())
    if config['mode'] not in ('explicit', 'implicit') or config['max_steps'] < 1:
        raise ValueError('invalid_cache_config')
    return config


class QmerFeaturizer(MeganTrainingSamplesFeaturizer):
    def __init__(self):
        self.config = cache_config()
        super().__init__(DefaultSplit(), n_jobs=1, key='qmer7_' + self.config['mode'],
                         max_n_steps=self.config['max_steps'], forward=True, action_order='dfs')

    def featurize_dataset(self, dataset):
        raise RuntimeError('Use qmer_prepare.py: fit train -> freeze -> transform; native joint train+val fitting is forbidden')

    def validate_release(self, feat_dir):
        root = Path(self.dir(feat_dir))
        gate = json.loads((root / 'release.json').read_text())
        pilot = os.environ.get('QMER_PILOT') == '1'
        if not gate['complete'] or not gate['train_all_passed']:
            raise RuntimeError('incomplete_or_failed_train_supervision')
        if gate['scope'] != 'full' and not pilot:
            raise RuntimeError('pilot_cache_cannot_start_benchmark_training')
        if gate['scope'] == 'full' and gate['train_rows'] != 2808778:
            raise RuntimeError('unexpected_train_count')
        if gate['config'] != self.config:
            raise RuntimeError('cache_config_mismatch')
        import hashlib
        for name, expected in gate['hashes'].items():
            h = hashlib.sha256()
            with open(root / name, 'rb') as f:
                for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                    h.update(block)
            if h.hexdigest() != expected:
                raise RuntimeError('cache_manifest_hash_mismatch:' + name)
        return gate

    def load(self, feat_dir):
        self.validate_release(feat_dir)
        return super().load(feat_dir)

    def has_finished(self, feat_dir):
        root = Path(self.dir(feat_dir))
        return super().has_finished(feat_dir) and (root / 'release.json').is_file()


def samples_to_native(samples, vocab, max_nodes):
    """Preserve upstream ravel encoding, target positions and hard flags."""
    nodes, bonds, rows = [], [], []
    for s in samples:
        n = len(s['nodes'])
        if n > max_nodes:
            raise ValueError('node_capacity')
        nodes.append(sparse.csr_matrix((s['nodes'], ([0] * n, range(n))), shape=(1, max_nodes)))
        values, rr, cc = s['adj']
        bonds.append(sparse.csr_matrix((values, ([0] * len(values),
                             np.asarray(rr) * max_nodes + np.asarray(cc))), shape=(1, max_nodes ** 2)))
        rows.append([vocab['action2ind'][s['action_tuple']], s['atom_map1'], s['atom_map2'], n, int(s['is_hard'])])
    return {'atom': sparse.vstack(nodes).tocsr(), 'bond': sparse.vstack(bonds).tocsr(),
            'sample_data': sparse.csr_matrix(np.asarray(rows, dtype=np.int64))}


def validate_masks(samples, vocab, featurizer, max_nodes):
    """Execute actual native train and inference masks, not a reimplementation."""
    from src.model.megan_utils import generate_batch, get_base_action_masks, generate_eval_batch
    from src.feat.mol_graph import unravel_atom_features, unravel_bond_features
    data = samples_to_native(samples, vocab, max_nodes)
    meta = pd.DataFrame([{'start_ind': 0, 'n_samples': len(samples)}])
    batch = generate_batch(np.array([0]), meta, featurizer, data, vocab)
    nodes_count = batch['node_features'].shape[2]
    train_ok = True
    for step, s in enumerate(samples):
        a1, a2 = s['atom_map1'], s['atom_map2']
        if a1 < a2:
            a1, a2 = a2, a1
        action_id = vocab['action2ind'][s['action_tuple']]
        if a2 == -1:
            valid = batch['atom_action_mask'][0, step, a1, vocab['atom_action_num'][action_id]]
        else:
            valid = batch['bond_action_mask'][0, step, a2, a1, vocab['bond_action_num'][action_id]]
        train_ok &= bool(valid.item())
    tensor = featurizer.to_tensor_batch({**data, 'max_n_nodes': nodes_count}, vocab)
    graphs = [(tensor['bond'][i].cpu().numpy(), tensor['atom'][i].cpu().numpy()) for i in range(len(samples))]
    base = get_base_action_masks(nodes_count, vocab)
    inference = generate_eval_batch(graphs, base)
    infer_ok = True
    for i, s in enumerate(samples):
        a1, a2 = s['atom_map1'], s['atom_map2']
        if a1 < a2:
            a1, a2 = a2, a1
        action_id = vocab['action2ind'][s['action_tuple']]
        valid = (inference['atom_action_mask'][0, a1, vocab['atom_action_num'][action_id]] if a2 == -1
                 else inference['bond_action_mask'][i, a2, a1, vocab['bond_action_num'][action_id]])
        infer_ok &= bool(valid.item())
    return {'train_mask': train_ok, 'inference_mask': infer_ok}
