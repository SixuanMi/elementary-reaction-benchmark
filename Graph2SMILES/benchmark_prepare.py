"""Export supervised CSVs and unique-R queries, without reading held-out into vocab.

This module intentionally does not import Torch: official chemistry preprocessing
can use the benchmark RDKit runtime separately from the model runtime.
"""
import argparse
import collections
import csv
import gzip
import json
import sqlite3
from pathlib import Path
from benchmark_io import SPECIALS, IDENTITY_POLICY, chemistry, endpoint, tokens, sha256, write_json
import qmer_adapter


def prepare(files, output, rdkit_version='2026.03.1', max_src_len=1024, max_tgt_len=1024):
    adapter = chemistry(rdkit_version)
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(str(out / 'queries.sqlite'))
    db.execute('CREATE TABLE queries (qid TEXT PRIMARY KEY, split TEXT, r TEXT)')
    db.execute('CREATE TABLE labels (qid TEXT, pkey TEXT, p TEXT, PRIMARY KEY(qid,pkey))')
    db.execute('CREATE TABLE fit_endpoints (key TEXT PRIMARY KEY)')
    vocab = collections.Counter(); report = {'splits': {}, 'rdkit': rdkit_version, 'identity_policy':IDENTITY_POLICY,
        'adapter_sha256': sha256(qmer_adapter.__file__), 'source_files': {}}
    try:
        for split in ['train', 'val', 'test']:
            if split not in files: continue
            source = files[split]; report['source_files'][split] = {'path':str(source),'sha256':sha256(source)}
            counts = collections.Counter()
            with (out / f'src-{split}.txt').open('w') as fs, (out / f'tgt-{split}.txt').open('w') as ft, \
                 (out / f'{split}-sequence-audit.jsonl').open('w') as audit, \
                 (gzip.open(source, 'rt') if str(source).endswith('.gz') else open(source)) as f:
                reader = csv.DictReader(f)
                for rowno, row in enumerate(reader, 1):
                    rowid = row.get('sample_id') or row.get('record_id') or str(rowno)
                    try:
                        # Explicit fields only: never use archived pre-spectator source_reaction_smiles.
                        r, rkey = endpoint(adapter, row['R_unmapped_smiles'])
                        p, pkey = endpoint(adapter, row['P_unmapped_smiles'])
                        rt, pt = tokens(r), tokens(p)
                    except Exception as exc:
                        write_json(out/'failure.json', {'split':split,'row':rowno,'row_id':rowid,'error':str(exc)})
                        raise ValueError(f'{split}:{rowid}: invalid endpoint') from exc
                    old = db.execute('SELECT split,r FROM queries WHERE qid=?',(rkey,)).fetchone()
                    if old and old[0] != split:
                        raise ValueError(f'R query leaks across splits: {rkey}: {old[0]} / {split}')
                    if old and old[1] != r: raise ValueError('Endpoint hash collision')
                    if split == 'train':
                        db.executemany('INSERT OR IGNORE INTO fit_endpoints VALUES (?)',[(rkey,),(pkey,)])
                    elif db.execute('SELECT 1 FROM fit_endpoints WHERE key=?',(rkey,)).fetchone():
                        raise ValueError('Held-out R was visible in training R/P: '+rkey)
                    db.execute('INSERT OR IGNORE INTO queries VALUES (?,?,?)',(rkey,split,r))
                    db.execute('INSERT OR IGNORE INTO labels VALUES (?,?,?)',(rkey,pkey,p))
                    problems = {}
                    for side, seq, limit in [('R',rt,max_src_len),('P',pt,max_tgt_len)]:
                        if len(seq)+1 > limit: problems[side+'_overlength'] = len(seq)+1
                        if split != 'train':
                            oov = sorted(set(seq)-set(vocab))
                            if oov: problems[side+'_oov'] = oov
                    if problems:
                        audit.write(json.dumps({'row_id':rowid,'row':rowno,**problems})+'\n')
                        counts.update(problems.keys())
                        if split == 'train':
                            raise ValueError(f'Train target/source exceeds configured limit: {rowid}: {problems}')
                    if split == 'train': vocab.update(rt); vocab.update(pt)
                    fs.write(' '.join(rt)+'\n'); ft.write(' '.join(pt)+'\n')
                    counts['rows'] += 1
                    if rowno % 10000 == 0: db.commit()
            if not counts['rows']: raise ValueError('Empty split: '+split)
            db.commit()
            with (out/f'{split}-queries.jsonl').open('w') as fq, (out/f'{split}-gold.jsonl').open('w') as fg:
                for qid,r in db.execute('SELECT qid,r FROM queries WHERE split=? ORDER BY rowid',(split,)):
                    ps = [x[0] for x in db.execute('SELECT p FROM labels WHERE qid=? ORDER BY pkey',(qid,))]
                    fq.write(json.dumps({'query_id':qid,'R':r})+'\n')
                    fg.write(json.dumps({'query_id':qid,'P':ps})+'\n')
                    counts['queries'] += 1
            report['splits'][split] = dict(counts)
        if not vocab: raise ValueError('A nonempty train split is required')
        with (out/'vocab_smiles.txt').open('w') as f:
            f.write('\n'.join(SPECIALS)+'\n')
            for token,count in vocab.items(): f.write(f'{token}\t{count}\n')
        report['vocab_source'] = 'train R/P only'
        report['max_src_len'] = max_src_len; report['max_tgt_len'] = max_tgt_len
        report['files'] = {p.name:sha256(p) for p in out.iterdir() if p.suffix in ['.txt','.jsonl']}
        write_json(out/'manifest.json',report)
        (out/'READY').write_text('Export complete; see sequence audits before binary encoding.\n')
        return report
    finally:
        db.close()


if __name__ == '__main__':
    a=argparse.ArgumentParser(__doc__)
    a.add_argument('--train',required=True); a.add_argument('--val'); a.add_argument('--test')
    a.add_argument('--output',required=True); a.add_argument('--rdkit-version',default='2026.03.1')
    a.add_argument('--max-src-len',type=int,default=1024); a.add_argument('--max-tgt-len',type=int,default=1024)
    args=a.parse_args()
    prepare({s:getattr(args,s) for s in ['train','val','test'] if getattr(args,s)},args.output,args.rdkit_version,args.max_src_len,args.max_tgt_len)
