"""Behavioral regressions for QMER task adaptation; CPU only."""
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))
Path(os.environ['QMER_OUTPUT']).mkdir(parents=True, exist_ok=True)
import numpy as np
from rdkit import Chem
from src.qmer.core import *
from src.qmer.cache import validate_masks
from src.qmer.scoring import endpoint_key, score_query
from src.feat.graph_features import ATOM_PROPS, BOND_PROPS
from src.feat.reaction_actions import BondEditAction
from src.feat.megan_graph import MeganTrainingSamplesFeaturizer
from src.split.basic_splits import DefaultSplit


def main():
    results = {}
    props = {'atom': {**ATOM_PROPS, 'formal_charge': list(range(-4, 5)),
                     'num_explicit_hs': list(range(9))}, 'bond': BOND_PROPS}
    vocab = make_vocab(props)
    # This is a structural regression, not an assumed dataset row.
    forward = {'record_id': 'micro_methanol_H2',
       'R_smiles': '[C:1]([H:2])([H:3])([H:4])[O:5][H:6]',
       'P_smiles': '[C:1]([H:2])([H:3])=[O:5].[H:4][H:6]'}
    reverse = {'record_id': 'micro_H2_consumption',
               'R_smiles': forward['P_smiles'], 'P_smiles': forward['R_smiles']}
    for row in (forward, reverse):
        implicit = replay(row, 'implicit', vocab)
        explicit, samples = replay(row, 'explicit', vocab, keep_samples=True)
        assert not implicit['passed'], implicit
        assert explicit['passed'], explicit
        actions = [s['action_tuple'] for s in samples]
        frozen = make_vocab(props, actions)
        f = MeganTrainingSamplesFeaturizer(DefaultSplit(), n_jobs=1, forward=True)
        masks = validate_masks(samples, frozen, f, 32)
        assert all(masks.values()), masks
        results[row['record_id']] = {'implicit': implicit['status'], 'explicit': explicit['status'], **masks}
    short = replay(forward, 'explicit', vocab, limit=1)
    assert not short['passed'] and short['status'] == 'length_truncated'
    stop_only = make_vocab(props, [('stop',)])
    oov = replay(forward, 'explicit', stop_only)
    assert not oov['passed'] and 'action_oov' in oov['error']
    try:
        StrictCache(vocab['props'], 'explicit').get_atom(tuple([0] * len(AK)))
    except RuntimeError:
        results['oov_no_input_fallback'] = True
    else:
        raise AssertionError('unknown atom silently reconstructed')
    results['length_and_frozen_action_boundary'] = True
    # Identical chemical identity for ordinary implicit/explicit water, but not H2 omission.
    assert endpoint_key('[H]O[H]') == endpoint_key('O')
    assert endpoint_key('C=O.[H][H]') != endpoint_key('C=O')
    assert endpoint_key('O.O') != endpoint_key('O')
    assert endpoint_key('CC.O.N') != endpoint_key('CC.O')
    assert endpoint_key('[13CH4]') != endpoint_key('C')
    results['full_product_scoring'] = True
    c = score_query('C=O.[H][H]', ['C=O.[H][H]'], [{'smiles': 'C=O'}, {'smiles': 'C=O'}], 2)
    assert c['hits'] == 0 and c['fill'] == 0.5
    results['ordered_unique_no_replenish'] = True
    # Non-aromatic vocab must not fail ordinary bond changes.
    tiny = make_vocab({**props, 'atom': {**props['atom'], 'is_aromatic': [0]}})
    BondEditAction(1, 2, 1, 0, tiny)
    try:
        BondEditAction(1, 2, 12, 0, tiny)
    except KeyError:
        results['aromatic_vocab_boundary'] = True
    else:
        raise AssertionError('missing aromatic code silently accepted')
    # Demonstrate the actual RDKit stale flag and the corrected action behavior.
    benzene = Chem.MolFromSmiles('c1ccccc1')
    for i, a in enumerate(benzene.GetAtoms(), 1):
        a.SetAtomMapNum(i)
    stale = Chem.RWMol(benzene)
    stale.GetBondBetweenAtoms(0, 1).SetBondType(Chem.BondType.SINGLE)
    assert stale.GetBondBetweenAtoms(0, 1).GetIsAromatic()
    changed = BondEditAction(1, 2, 1, 0, vocab).apply(Chem.RWMol(benzene))
    assert not changed.GetBondBetweenAtoms(0, 1).GetIsAromatic()
    results['aromatic_stale_flag_reproduced_and_fixed'] = True
    # R-only public input is invariant to arbitrary legal map values and traversal.
    r = public.parse(forward['R_smiles'])
    for i, a in enumerate(r.GetAtoms()):
        a.SetAtomMapNum(10 + 3 * i)
    altered = Chem.MolToSmiles(Chem.RenumberAtoms(r, list(reversed(range(r.GetNumAtoms())))), canonical=False)
    for mode in MODES:
        source, ph = query(forward['R_smiles'], mode)
        other, oh = query(altered, mode)
        pair_r, _, pair_hash = pair(forward['R_smiles'], forward['P_smiles'], mode)
        assert ph == oh == pair_hash
        assert model_input_hash(source, vocab) == model_input_hash(other, vocab) == model_input_hash(pair_r, vocab)
    results['r_only_map_traversal_target_independence'] = True
    output = Path(os.environ['QMER_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'regressions.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results))


if __name__ == '__main__':
    main()
