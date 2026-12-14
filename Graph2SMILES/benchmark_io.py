"""Pure-Python benchmark contracts; chemistry uses the frozen QMER adapter."""
import hashlib
import json
import math
import re
from pathlib import Path

SPECIALS = ['_PAD', '_UNK', '_SOS', '_EOS']
IDENTITY_POLICY = 'qmer_explicitH_graph_with_H_expansion_v1'
# Identical SMILES pattern to upstream utils.data_utils.tokenize_smiles.
TOKEN_RE = re.compile(r'(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])')


def tokens(s):
    result = TOKEN_RE.findall(s)
    if not s or ''.join(result) != s:
        raise ValueError('Empty SMILES or tokenization mismatch: ' + repr(s))
    return result


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f'Empty JSONL record: {path}:{i}')
            yield json.loads(line)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def chemistry(expected_version):
    from rdkit import rdBase
    import qmer_adapter
    if rdBase.rdkitVersion != expected_version:
        raise ValueError(f'RDKit {rdBase.rdkitVersion} != requested identity runtime {expected_version}')
    return qmer_adapter


def endpoint(adapter, s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError('Empty chemical endpoint')
    from rdkit import Chem
    # Unify bracket/implicit H with the benchmark's explicit-H atom graph.
    # Existing fully explicit QMER inputs are unchanged; isotope H stays explicit.
    public = adapter.canonical_graph(Chem.AddHs(adapter.parse(s)))
    if not public['atoms']:
        raise ValueError('Zero-atom chemical endpoint')
    return public['smiles'], adapter.input_hash(public)


def prediction_record(ids, score, vocab_tokens, eos_id, max_length):
    ids = [int(i) for i in ids]
    ended = bool(ids) and ids[-1] == eos_id
    content = ids[:-1] if ended else ids
    valid_ids = all(0 <= i < len(vocab_tokens) for i in content)
    text = ' '.join(vocab_tokens[i] for i in content) if valid_ids else ''
    score = float(score)
    return {'token_ids': ids, 'tokenized_smiles': text, 'raw_smiles': ''.join(text.split()),
            'score': score if math.isfinite(score) else None, 'ended_with_eos': ended,
            'valid_token_ids': valid_ids,
            'termination_reason': 'eos' if ended else ('max_length' if len(ids) >= max_length else 'unfinished')}
