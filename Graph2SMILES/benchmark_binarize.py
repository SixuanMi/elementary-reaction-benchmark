"""Checked binary encoding, with R-only dummy targets and explicit query mapping."""
import argparse
import json
from pathlib import Path
import numpy as np
import preprocess
from benchmark_io import jsonl, sha256, tokens, write_json
from utils.data_utils import load_vocab, get_graph_features_from_smi, collate_graph_features


class SourceUnknownVocab(dict):
    def __missing__(self, key):
        return self['_UNK']


def encode(export, split, output, queries=False, allow_source_unk=False, workers=1):
    export, out = Path(export), Path(output)
    if not (export/'READY').is_file(): raise ValueError('Incomplete export')
    manifest=json.loads((export/'manifest.json').read_text())
    for name,h in manifest['files'].items():
        if sha256(export/name)!=h: raise ValueError('Export hash mismatch: '+name)
    out.mkdir(parents=True,exist_ok=False)
    vocab_file=export/'vocab_smiles.txt'; vocab=load_vocab(str(vocab_file))
    max_src, max_tgt = manifest['max_src_len'], manifest['max_tgt_len']
    preprocess.G_vocab=vocab
    if not queries:
        if allow_source_unk: raise ValueError('UNK override only allowed for R-only queries')
        preprocess.binarize_g2s(str(export/f'src-{split}.txt'),str(export/f'tgt-{split}.txt'),split,str(out),max_src,max_tgt,workers)
        write_json(out/'manifest.json',{'role':'supervised','export_manifest_sha256':sha256(export/'manifest.json'),'vocab_sha256':sha256(vocab_file),'npz_sha256':sha256(out/f'{split}.npz')})
        return
    # Full queries/gold stay in export. Only this explicit mapped subset enters the NPZ.
    accepted=[]; seen=set()
    with (out/'src.txt').open('w') as fs, (out/'dummy.txt').open('w') as ft, \
         (out/'query_status.jsonl').open('w') as status:
        for row in jsonl(export/f'{split}-queries.jsonl'):
            qid=row['query_id']
            if qid in seen: raise ValueError('Duplicate query ID')
            seen.add(qid); info={'query_id':qid}
            try:
                seq=tokens(row['R']); oov=sorted(set(seq)-set(vocab))
                if len(seq)+1>max_src: raise ValueError('source_overlength')
                if oov and not allow_source_unk: raise ValueError('source_oov: '+repr(oov))
                features=get_graph_features_from_smi((0,row['R'],False))
                collate_graph_features([(features[0],features[2],features[4],features[6],features[8],features[9])])
            except Exception as exc:
                info.update(status='unencodable',error=str(exc))
            else:
                info.update(status='encoded',encoded_index=len(accepted),source_oov=oov)
                accepted.append(row); fs.write(' '.join(seq)+'\n'); ft.write('\n')
            status.write(json.dumps(info)+'\n')
    query_manifest=out/'encoded_queries.jsonl'
    with query_manifest.open('w') as f:
        for row in accepted: f.write(json.dumps(row)+'\n')
    meta={'role':'R_only_queries','rows':len(accepted),'total_queries':len(seen),
          'vocab_sha256':sha256(vocab_file),'query_manifest_sha256':sha256(query_manifest),
          'export_manifest_sha256':sha256(export/'manifest.json'),'source_unk_enabled':allow_source_unk}
    if accepted:
        preprocess.G_vocab=SourceUnknownVocab(vocab) if allow_source_unk else vocab
        preprocess.binarize_g2s(str(out/'src.txt'),str(out/'dummy.txt'),'queries',str(out),max_src,1,workers,allow_dummy_target=True)
        with np.load(out/'queries.npz') as data:
            if data['tgt_token_ids'].shape!=(len(accepted),1) or not np.all(data['tgt_token_ids']==vocab['_EOS']) or not np.all(data['tgt_lens']==1):
                raise ValueError('Dummy target contract violated')
        meta['npz_sha256']=sha256(out/'queries.npz')
        write_json(out/'queries.npz.manifest.json',meta)
    write_json(out/'encoding_summary.json',meta)
    (out/'READY').write_text('Encoding complete; missing queries must remain in evaluation denominator.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--export',required=True);p.add_argument('--split',required=True,choices=['train','val','test'])
    p.add_argument('--output',required=True);p.add_argument('--queries',action='store_true')
    p.add_argument('--allow-source-unk',action='store_true');p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();encode(a.export,a.split,a.output,a.queries,a.allow_source_unk,a.workers)
