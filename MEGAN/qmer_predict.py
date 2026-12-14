"""R-only, one prediction per query; native MEGAN beam probability ranking."""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))


def predict(args):
    import gin
    import torch
    from src.qmer.cache import QmerFeaturizer
    from src.qmer.core import query, check_features, StrictCache
    from src.model.megan import Megan
    from src.model.megan_utils import get_base_action_masks
    from src.model.beam_search import beam_search
    # Register original train gin parameters without executing training.
    spec = importlib.util.spec_from_file_location('qmer_native_train', ROOT / 'bin/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if args.vocab_dir:
        vocab_root = Path(args.vocab_dir)
    else:
        vocab_root = Path(args.model)
    saved_config = vocab_root / 'qmer_cache_config.json'
    external_config = os.environ.get('QMER_CACHE_CONFIG')
    if external_config and json.loads(Path(external_config).read_text()) != json.loads(saved_config.read_text()):
        raise ValueError('prediction_config_does_not_match_checkpoint')
    os.environ['QMER_CACHE_CONFIG'] = str(saved_config)
    gin.parse_config_file(str(vocab_root / 'config.gin'))
    feat = QmerFeaturizer()
    cfg = feat.config
    vocab = feat.get_actions_vocabulary(str(vocab_root))
    from qmer_prepare import sha
    release_file = vocab_root / 'qmer_release.json'
    vocab_manifest = vocab_root / 'vocab_sha256.json'
    if release_file.is_file():
        release = json.loads(release_file.read_text())
        for name in ('all_actions.json', 'prop2oh.json'):
            if sha(Path(feat.dir(str(vocab_root))) / name) != release['hashes'][name]:
                raise ValueError('checkpoint_vocabulary_hash_mismatch:' + name)
    elif vocab_manifest.is_file():
        release = json.loads(vocab_manifest.read_text())
        for name in ('all_actions.json', 'prop2oh.json'):
            if sha(Path(feat.dir(str(vocab_root))) / name) != release['hashes'][name]:
                raise ValueError('checkpoint_vocabulary_hash_mismatch:' + name)
    else:
        raise FileNotFoundError(f'Missing vocab hash manifest (qmer_release.json or vocab_sha256.json) in {vocab_root}')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Megan(n_atom_actions=vocab['n_atom_actions'], n_bond_actions=vocab['n_bond_actions'],
                  prop2oh=vocab['prop2oh']).to(device)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (Path(args.model) / 'model_best.pt')
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    model_dir = ckpt_path.parent
    cache = StrictCache(vocab['props'], cfg['mode'])
    seen = set()
    with open(args.queries) as source, open(args.out, 'x') as dest, torch.no_grad():
        for line in source:
            row = json.loads(line)
            if set(row) != {'query_id', 'R_smiles'}:
                raise ValueError('R-only query file must contain only query_id and R_smiles')
            query_id = row['query_id']
            if query_id in seen:
                raise ValueError('duplicate_query_id:' + str(query_id))
            seen.add(query_id)
            result = {'query_id': query_id, 'status': 'ok', 'candidates': []}
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                mol, public_hash = query(row['R_smiles'], cfg['mode'])
                result['public_input_sha256'] = public_hash
                check_features(mol, vocab)
                if mol.GetNumAtoms() + 1 > cfg['max_nodes']:
                    raise ValueError('input_node_capacity')
                masks = get_base_action_masks(cfg['max_nodes'], vocab)
                paths = beam_search([model], [mol], masks, vocab, cache,
                                    max_steps=cfg['max_steps'], beam_size=args.beam,
                                    max_atoms=cfg['max_nodes'] - 1, filter_duplicates=False,
                                    filter_incorrect=False)[0]
                for p in paths:
                    result['candidates'].append({'smiles': p['final_smi'], 'score': float(p['prob']),
                        'n_steps': int(p['n_steps']), 'actions': [
                            {'tuple': a.get_tuple(), 'atom1': a.atom_map1, 'atom2': a.atom_map2,
                             'prob': float(prob)} for a, prob in p['actions']]})
                if not paths:
                    result['status'] = 'no_completed_path'
            except Exception as exc:
                result.update(status='failed', error=type(exc).__name__ + ':' + str(exc))
            if device == 'cuda':
                torch.cuda.synchronize()
            result['seconds'] = time.perf_counter() - start
            dest.write(json.dumps(result) + '\n')
            dest.flush()
    Path(args.out + '.manifest.json').write_text(json.dumps({'queries': len(seen), 'beam': args.beam,
        'cache_config': cfg, 'device': device, 'batch_queries': 1, 'model': str(model_dir),
        'timing_includes_input_preparation': True, 'timing_excludes_model_load': True}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=None, help='Legacy model directory containing model_best.pt + vocab')
    p.add_argument('--checkpoint', default=None, help='Direct path to checkpoint .pt file (use with --vocab-dir)')
    p.add_argument('--vocab-dir', default=None, help='Directory containing config.gin, qmer_cache_config.json, vocab_sha256.json, and qmer7_explicit_for_default_24_dfs/')
    p.add_argument('--queries', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--beam', type=int, default=128)
    args = p.parse_args()
    if not args.model and not (args.checkpoint and args.vocab_dir):
        p.error('Provide either --model <dir> or both --checkpoint <pt> and --vocab-dir <dir>')
    if args.beam < 1:
        p.error('beam must be positive')
    predict(args)
