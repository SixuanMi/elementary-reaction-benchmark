import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root.parent
pilot = runs / 'r_only_200e_pilot_20261201'
baseline = runs / 'r_only_945k_id_ood128_20261114'
selections = runs / 'r_only_resume200_20261130' / 'SEED_COMPARISON.json'
expected = {'id': (73720, 351114), 'ood_size': (20000, 64427), 'ood_element': (20000, 62436)}
ks = [1, 3, 5, 10, 20, 30, 50]

def read(path):
    return json.loads(path.read_text())

def save(path, data):
    path.write_text(json.dumps(data, indent=2))

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

seeds = {r['seed']: r['best'] for r in read(selections)['runs']}
assert set(seeds) == {2025, 2026, 2027}
panels = {}
chunks = {}
for split, counts in expected.items():
    base = baseline / split
    old = read(base / 'PREPARATION.json')
    assert (old['selected_unique_R'], old['unique_directed_labels']) == counts and set(ks).issubset(old['K'])
    info = {k: old[k] for k in ('selected_unique_R', 'unique_directed_labels', 'K', 'chunk_count', 'chunk_input_sha256', 'source_queries', 'source_queries_sha256', 'source_csv', 'source_csv_sha256')}
    info['K'] = ks
    for source in ('source_queries', 'source_csv'):
        assert digest(Path(info[source])) == info[source + '_sha256']
    seen = set()
    rows = labels = 0
    chunks[split] = []
    for i in range(info['chunk_count']):
        folder = base / 'chunks' / f'{i:04d}'
        chunk = read(folder / 'PREPARATION.json')
        native = folder / 'reactants_only_native_interface.txt'
        assert digest(native) == info['chunk_input_sha256'][folder.name]
        queries = read(folder / 'queries_and_labels.json')
        lines = native.read_text().splitlines()
        assert len(lines) == len(queries) == chunk['selected_unique_R'] and rows == chunk['query_offset']
        chunks[split].append((folder, dict(K=ks, selected_unique_R=len(queries), query_offset=rows, split=split, chunk_index=i)))
        for q, line in zip(queries, lines):
            endpoint = q['query']['R_endpoint_id']
            reactant = q['representative_R_smiles']
            assert endpoint not in seen and q['query_index'] == rows
            assert line == f'{reactant}>>{reactant}|{endpoint}'
            seen.add(endpoint)
            n = len({label['P_endpoint_id'] for label in q['labels']})
            assert n == len(q['labels']) == q['query']['full_n_products'] and n > 0
            rows += 1
            labels += n
    assert (rows, labels) == counts
    panels[split] = info
    print(split, rows, labels, flush=True)

for seed, best in sorted(seeds.items()):
    job = root / str(seed)
    job.mkdir()
    src = pilot / str(seed)
    meta = read(src / 'PREPARATION.json')
    assert meta['checkpoint'] == best['path'] and meta['checkpoint_step'] == best['step']
    assert digest(Path(meta['checkpoint'])) == meta['checkpoint_sha256']
    for filename in ('infer.py', 'finalize.py', 'score_chunk.py', 'set_metrics.py'):
        shutil.copyfile(src / filename, job / filename)
    for split, panel in panels.items():
        for source, chunk in chunks[split]:
            folder = job / split / 'chunks' / source.name
            folder.mkdir(parents=True)
            for fname in ('reactants_only_native_interface.txt', 'queries_and_labels.json'):
                (folder / fname).symlink_to(source / fname)
            save(folder / 'PREPARATION.json', chunk)
        save(job / split / 'PREPARATION.json', panel)
    meta.update(splits=panels, samples_per_R=128, test_batch_size=1024, generation_seed_base=2026)
    save(job / 'PREPARATION.json', meta)
    print(seed, best['step'], flush=True)
