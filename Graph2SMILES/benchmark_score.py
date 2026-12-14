"""Full-manifest unique-query multilabel scoring; never use upstream --do_score."""
import argparse
import collections
import json
import math
from pathlib import Path
from benchmark_io import IDENTITY_POLICY, chemistry, endpoint, jsonl, sha256, write_json
import qmer_adapter


def score(gold_file, predictions_file, output, rdkit_version='2026.03.1', ks=(1,3,5,10,20,30), budget=30, require_eos=True, export_manifest=None, prediction_meta=None, missing_inference_reason=None):
    if not ks or min(ks)<1 or max(ks)>budget: raise ValueError('K must lie within the raw candidate budget')
    adapter=chemistry(rdkit_version)
    if Path(output).exists() or Path(str(output)+'.queries.jsonl').exists(): raise FileExistsError(output)
    if prediction_meta:
        pm=json.loads(Path(prediction_meta).read_text())
        if pm['raw_output_sha256']!=sha256(predictions_file) or pm['n_best']!=budget:
            raise ValueError('Prediction file or raw candidate budget differs from inference metadata')
        if not export_manifest or pm['export_manifest_sha256']!=sha256(export_manifest):
            raise ValueError('Prediction/gold export manifest mismatch')
    if export_manifest:
        m=json.loads(Path(export_manifest).read_text())
        if m['rdkit']!=rdkit_version or m['adapter_sha256']!=sha256(qmer_adapter.__file__) or m['identity_policy']!=IDENTITY_POLICY:
            raise ValueError('Chemistry identity differs from export')
        if m['files'].get(Path(gold_file).name)!=sha256(gold_file): raise ValueError('Gold hash mismatch')
    preds={}
    for row in jsonl(predictions_file):
        q=row['query_id']
        if q in preds: raise ValueError('Duplicate predicted query: '+q)
        preds[q]=row
    if missing_inference_reason and (preds or prediction_meta):
        raise ValueError('Absent inference requires empty predictions and no completed-job metadata')
    counts=collections.Counter(); sums={k:collections.Counter() for k in ks}; seen=set()
    with open(str(output)+'.queries.jsonl','x') as fq:
        for gold in jsonl(gold_file):
            q=gold['query_id']
            if q in seen: raise ValueError('Duplicate gold query')
            seen.add(q)
            truth={endpoint(adapter,p)[1] for p in gold['P']}
            if not truth: raise ValueError('Query has no gold labels')
            row=preds.pop(q,None); accepted=[]; unique=set()
            if row is None: counts['missing_queries']+=1
            else:
                cs=row.get('candidates',[])
                if len(cs)>budget: raise ValueError('Prediction exceeds declared raw budget')
                if [c['raw_rank'] for c in cs]!=list(range(1,len(cs)+1)):
                    raise ValueError('Noncontiguous/duplicate candidate rank')
                if row.get('status','ok')!='ok' and cs: raise ValueError('Failed query contains candidates')
                if row.get('status','ok')!='ok': counts['failed_queries']+=1
                for c in cs:
                    counts['raw_candidates']+=1
                    value=c.get('score')
                    if not isinstance(value,(int,float)) or not math.isfinite(value):
                        counts['nonfinite']+=1;continue
                    if require_eos and not c.get('ended_with_eos',False):
                        counts['unfinished']+=1;continue
                    if not c.get('valid_token_ids',True): counts['invalid']+=1;continue
                    try: key=endpoint(adapter,c['raw_smiles'])[1]
                    except (ValueError,AssertionError,RuntimeError): counts['invalid']+=1;continue
                    if key in unique: counts['duplicate_candidates']+=1;continue
                    unique.add(key);accepted.append(key);counts['accepted_candidates']+=1
            counts['queries']+=1;counts['gold_labels']+=len(truth)
            per={'query_id':q,'gold_count':len(truth),'accepted_count':len(accepted),'hits':{}}
            for k in ks:
                h=len(truth.intersection(accepted[:k]));s=sums[k]
                s['hits']+=h;s['macro']+=h/len(truth);s['hit_queries']+=int(h>0)
                s['fill']+=min(len(accepted),k)/k
                per['hits'][str(k)]=h
            fq.write(json.dumps(per)+'\n')
    if preds: raise ValueError('Predictions contain query IDs outside the gold manifest')
    if not counts['queries']: raise ValueError('Empty gold manifest')
    result={'counts':dict(counts),'metrics':{str(k):{
        'MacroRecall':s['macro']/counts['queries'],'MicroRecall':s['hits']/counts['gold_labels'],
        'Hit':s['hit_queries']/counts['queries'],'Fill':s['fill']/counts['queries']} for k,s in sums.items()},
        'protocol':{'raw_budget':budget,'ks':list(ks),'require_eos':require_eos,
                    'ordering':'raw model rank; filter then graph-deduplicate then take K; no replenishment',
                    'missing_query_policy':'zero hits, retained in denominator'},
        'inference_status':'completed' if prediction_meta else ('absent' if missing_inference_reason else 'unbound_python_api'),
        'missing_inference_reason':missing_inference_reason,
        'rdkit':rdkit_version,'identity_policy':IDENTITY_POLICY,'adapter_sha256':sha256(qmer_adapter.__file__),
        'gold_sha256':sha256(gold_file),'predictions_sha256':sha256(predictions_file)}
    if Path(output).exists(): raise FileExistsError(output)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--gold',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--output',required=True);p.add_argument('--rdkit-version',default='2026.03.1')
    p.add_argument('--export-manifest',required=True)
    binding=p.add_mutually_exclusive_group(required=True)
    binding.add_argument('--prediction-meta')
    binding.add_argument('--missing-inference-reason',help='Explicit failure record; requires an empty predictions JSONL')
    p.add_argument('--ks',type=int,nargs='+',default=[1,3,5,10,20,30]);p.add_argument('--budget',type=int,default=30)
    p.add_argument('--allow-unfinished',action='store_true',help='Explicit protocol override; recorded in output')
    a=p.parse_args();score(a.gold,a.predictions,a.output,a.rdkit_version,a.ks,a.budget,not a.allow_unfinished,a.export_manifest,a.prediction_meta,a.missing_inference_reason)
