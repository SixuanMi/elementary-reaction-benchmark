"""Shared R-only representation, strict replay and complete endpoint identity."""
import collections
import hashlib
import json

import numpy as np
from rdkit import Chem

from src.qmer import public_adapter as public
from src.feat import ORDERED_ATOM_OH_KEYS as AK, ORDERED_BOND_OH_KEYS as BK
from src.feat.graph_features import try_get_atom_feature, try_get_bond_feature
from src.feat.utils import fix_explicit_hs
from src.feat.mol_graph import get_graph
from src.feat.featurize import ReactionSampleGenerator
from src.model.megan_utils import RdkitCache, mols_from_graph

MODES = ('implicit', 'explicit')


def identity(mol):
    """Map/stereo independent, full system identity; preserve H and multiplicity."""
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    # Reconstruct target and generated graphs through the same sanitized SMILES
    # parser before identity comparison. This removes construction-path state
    # without changing model inputs, actions, or beam ranking.
    serialized = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True,
                                  allHsExplicit=True)
    m = public.parse(serialized)  # removeHs=False; invalid chemistry still raises
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)


def inventory(m):
    x = Chem.AddHs(Chem.Mol(m))
    return (collections.Counter((a.GetAtomicNum(), a.GetIsotope()) for a in x.GetAtoms()),
            sum(a.GetFormalCharge() for a in x.GetAtoms()))


def explicit_contract(m):
    for a in m.GetAtoms():
        if a.GetNumExplicitHs() or a.GetNumImplicitHs():
            raise ValueError('incomplete_explicit_H_inventory')
        if a.GetIsotope() or a.GetNumRadicalElectrons():
            raise ValueError('unsupported_isotope_or_radical')
        a.SetNoImplicit(True)
    return m


def sorted_maps(m):
    return Chem.RenumberAtoms(m, sorted(range(m.GetNumAtoms()),
                                      key=lambda i: m.GetAtomWithIdx(i).GetAtomMapNum()))


def query(R_smiles, mode):
    """No target accepted. Returns actual model molecule and published public hash."""
    if mode not in MODES:
        raise ValueError(mode)
    pub = public.build_query_input(R_smiles)
    m = public.parse(pub['smiles'])
    for i, a in enumerate(m.GetAtoms(), 1):
        a.SetAtomMapNum(i)
    if mode == 'explicit':
        explicit_contract(m)
    else:
        m = fix_explicit_hs(m)
        for i, a in enumerate(m.GetAtoms(), 1):
            a.SetAtomMapNum(i)
    return m, public.input_hash(pub)


def pair(R_smiles, P_smiles, mode):
    pub = public.build_query_input(R_smiles)
    aligned = public.align_archived_pair(R_smiles, P_smiles, pub['smiles'])
    r = public.parse(aligned['R_bookkeeping_smiles'])
    p = public.parse(aligned['P_aligned_smiles'])
    if inventory(r) != inventory(p):
        raise ValueError('inventory_or_charge_mismatch')
    if mode == 'explicit':
        explicit_contract(r)
        explicit_contract(p)
    elif mode == 'implicit':
        r, p = fix_explicit_hs(r), fix_explicit_hs(p)
        mapping = {a.GetAtomMapNum(): i for i, a in enumerate(r.GetAtoms(), 1)}
        target_only = sorted({a.GetAtomMapNum() for a in p.GetAtoms()} - set(mapping))
        mapping.update({v: len(mapping) + i for i, v in enumerate(target_only, 1)})
        for m in (r, p):
            for a in m.GetAtoms():
                a.SetAtomMapNum(mapping[a.GetAtomMapNum()])
    else:
        raise ValueError(mode)
    r, p = sorted_maps(r), sorted_maps(p)
    if identity(r) != identity(public.parse(R_smiles)) or identity(p) != identity(public.parse(P_smiles)):
        raise ValueError('normalization_changed_endpoint')
    return r, p, aligned['input_sha256']


def property_sets(m):
    return {t: {k: {getter(obj, k) for obj in objs} for k in keys}
            for t, objs, keys, getter in [('atom', m.GetAtoms(), AK, try_get_atom_feature),
                                          ('bond', m.GetBonds(), BK, try_get_bond_feature)]}


def make_vocab(props, actions=None):
    props = {t: {k: set(v) for k, v in values.items()} for t, values in props.items()}
    for k in ('is_supernode', 'is_edited', 'is_reactant'):
        props['atom'][k] = {0, 1}
    props['bond']['is_edited'] = {0, 1}
    props['bond']['bond_type'].update(('self', 'supernode'))
    props = {t: {k: sorted(v, key=lambda x: (isinstance(x, str), x)) for k, v in values.items()}
             for t, values in props.items()}
    v = {'props': props, 'prop2oh': {t: {k: {x: i + 1 for i, x in enumerate(xs)}
         for k, xs in values.items()} for t, values in props.items()},
         'atom_feature_keys': list(AK), 'bond_feature_keys': list(BK),
         'atom_feat_ind': {k: i for i, k in enumerate(AK)},
         'bond_feat_ind': {k: i for i, k in enumerate(BK)}}
    if actions is not None:
        actions = sorted(set(actions) | {('stop',)}, key=repr)
        v.update(action_tuples=actions, action2ind={a: i for i, a in enumerate(actions)},
                 atom_actions=[a for a in actions if a[0] != 'change_bond'],
                 bond_actions=[a for a in actions if a[0] == 'change_bond'])
        v['n_atom_actions'], v['n_bond_actions'] = len(v['atom_actions']), len(v['bond_actions'])
        v['n_target_actions'] = max(v['n_atom_actions'], v['n_bond_actions'])
        for kind in ('atom', 'bond'):
            v[kind + '_action_num'] = {v['action2ind'][a]: i for i, a in enumerate(v[kind + '_actions'])}
        v['stop_action_num'] = v['atom_actions'].index(('stop',))
    return v


def graph(m, v, ravel=False):
    return get_graph(m, ravel=ravel, to_array=True, atom_prop2oh=v['prop2oh']['atom'],
                     bond_prop2oh=v['prop2oh']['bond'])


def check_features(m, v):
    props = property_sets(m)
    missing = [(t, k, x) for t, values in props.items() for k, xs in values.items()
               for x in xs if x not in v['prop2oh'][t][k]]
    if missing:
        raise ValueError('feature_oov:' + repr(missing))


class StrictCache(RdkitCache):
    def __init__(self, props, mode):
        super().__init__(props)
        self.mode = mode

    def get_atom(self, features):
        try:
            atom = Chem.Atom(super().get_atom(features))
        except ValueError as exc:
            # RuntimeError bypasses the native silent input-atom fallback.
            raise RuntimeError('unknown_atom_feature_no_fallback') from exc
        if self.mode == 'explicit':
            atom.SetNoImplicit(True)
        return atom

    def get_bond(self, features):
        if any(f < 1 for f in features):
            raise RuntimeError('unknown_bond_feature')
        return super().get_bond(features)


def decode(source, adj, nodes, v, mode):
    return mols_from_graph(StrictCache(v['props'], mode), source, {}, adj, nodes,
                           set(), only_edited=False)[0]


def model_input_hash(m, v):
    adj, nodes = graph(m, v)
    columns = [i for i, k in enumerate(AK) if k not in ('is_edited', 'is_reactant')]
    return hashlib.sha256(nodes[:, columns].astype('<i8').tobytes() +
                          adj[:, :, :2].astype('<i8').tobytes()).hexdigest()


def replay(row, mode, v, limit=64, keep_samples=False):
    out = {'record_id': row['record_id'], 'mode': mode, 'passed': False,
           'stop': False, 'step_consistent': True, 'actions': [], 'positions': []}
    samples = []
    try:
        r, p, ph = pair(row['R_smiles'], row['P_smiles'], mode)
        out['public_input_sha256'] = ph
        check_features(r, v)
        check_features(p, v)
        out['model_input_hash'] = model_input_hash(r, v)
        target_key = identity(public.parse(row['P_smiles']))
        gen = ReactionSampleGenerator(Chem.RWMol(r), p, v, forward=True, action_order='dfs')
        cols = [i for i, k in enumerate(AK) if k not in ('is_edited', 'is_reactant')]
        out['max_nodes'] = r.GetNumAtoms() + 1
        for _ in range(limit):
            check_features(gen.source_mol, v)
            sample = gen.gen_training_sample()
            action = sample['action_tuple']
            out['actions'].append(action)
            out['positions'].append([sample['atom_map1'], sample['atom_map2']])
            if 'action2ind' in v and action not in v['action2ind']:
                raise ValueError('action_oov:' + repr(action))
            check_features(gen.source_mol, v)
            a, n = gen.current_mol_graph
            aa, nn = graph(gen.source_mol, v)
            out['max_nodes'] = max(out['max_nodes'], len(n))
            out['step_consistent'] &= bool(a.shape == aa.shape and n.shape == nn.shape and
                np.array_equal(a, aa) and np.array_equal(n[:, cols], nn[:, cols]))
            if keep_samples:
                samples.append(sample)
            if action[0] == 'stop':
                out['stop'] = True
                break
        out['steps'] = len(out['actions'])
        for name, build in [('rdkit', lambda: gen.source_mol),
                            ('tensor', lambda: decode(r, *gen.current_mol_graph, v, mode))]:
            try:
                mol = build()
                out[name + '_exact'] = identity(mol) == target_key
                out[name + '_smiles'] = Chem.MolToSmiles(mol)
            except Exception as exc:
                out[name + '_exact'] = False
                out[name + '_error'] = type(exc).__name__ + ':' + str(exc)
        out['passed'] = out['stop'] and out['step_consistent'] and out['rdkit_exact'] and out['tensor_exact']
        out['status'] = ('pass' if out['passed'] else 'length_truncated' if not out['stop']
                         else 'state_mismatch' if not out['step_consistent'] else 'wrong_terminal')
    except Exception as exc:
        out['status'] = 'exception'
        out['error'] = type(exc).__name__ + ':' + str(exc)
    return (out, samples) if keep_samples else out
