import collections,hashlib,json,math,statistics,time
from pathlib import Path
from set_metrics import evaluate_queries,self_test
run=Path(__file__).resolve().parent
meta=json.loads((run/'PREPARATION.json').read_text())
def main():
    self_test();queries=[];seen=set();sizes=[];self_top=0;categories=collections.Counter();index=0
    invalid_R=0;invalid_candidates=0;invalid_samples=0
    partial=run/'candidate_lists.partial'
    with partial.open('w') as output:
        for c in range(meta['chunk_count']):
            folder=run/'chunks'/f'{c:04d}'
            summary=json.loads((folder/'metrics_summary.json').read_text())
            assert summary['rdkit_version']=='2024.03.3'
            assert summary['one_generation_per_R']
            for line in (folder/'candidate_lists.jsonl').open():
                r=json.loads(line)
                bad=r.get('invalid_serializations',[])
                invalid_R+=bool(bad);invalid_candidates+=len(bad);invalid_samples+=sum(x['sample_count'] for x in bad)
                assert r['query_index']==index;index+=1
                assert r['R_endpoint_id'] not in seen;seen.add(r['R_endpoint_id'])
                candidates=r['candidates'];sizes.append(len(candidates));self_top+=bool(candidates) and candidates[0]['unchanged_R']
                assert sum(r['native_sample_categories'])==50
                symbols=[p['matched_P_endpoint_id'] or 'unmatched:'+hashlib.sha256(p['smiles'].encode()).hexdigest() for p in candidates]
                assert len(symbols)==len(set(symbols))<=50
                assert candidates==sorted(candidates,key=lambda p:(-p['sample_count'],p['smiles']))
                queries.append({'labels':r['known_P_endpoint_ids'],'candidates':symbols})
                output.write(line)
            categories.update(summary['candidate_diagnostics']['native_sample_categories_total'])
    assert len(queries)==len(seen)==meta['selected_unique_R']
    assert sum(len(q['labels']) for q in queries)==meta['unique_directed_labels']
    partial.replace(run/'candidate_lists.jsonl')
    metrics=evaluate_queries(queries,meta['K'])
    # Independent direct set intersections and integer degree histogram bounds.
    degrees=[len(q['labels']) for q in queries];hist=collections.Counter(degrees)
    for row in metrics:
        k=row['K'];hits=[len(set(q['labels']).intersection(q['candidates'][:k])) for q in queries]
        independent={'Hit':sum(bool(x) for x in hits)/len(hits),'Recall':math.fsum(h/d for h,d in zip(hits,degrees))/len(hits),'Acc':sum(hits)/sum(degrees),'AllKnown':sum(h==d for h,d in zip(hits,degrees))/len(hits),'Hit_upper':1.0,'Recall_upper':math.fsum(n*min(k,d)/d for d,n in hist.items())/len(hits),'Acc_upper':sum(n*min(k,d) for d,n in hist.items())/sum(degrees),'AllKnown_upper':sum(n for d,n in hist.items() if d<=k)/len(hits)}
        for name,value in independent.items():assert math.isclose(row[name],value,rel_tol=1e-10,abs_tol=1e-12),(name,row[name],value)
        for name in ['Hit','Recall','Acc','AllKnown']:assert 0<=row[name]<=row[name+'_upper']+1e-12
    for a,b in zip(metrics,metrics[1:]):
        assert all(a[n]<=b[n]+1e-12 for n in ['Hit','Recall','Acc','AllKnown'])
    result={'completed_unix':time.time(),'preparation':meta,'metrics':metrics,'one_generation_per_R':True,'unique_R':len(queries),'unique_directed_labels':sum(degrees),'raw_samples':len(queries)*50,'candidate_diagnostics':{'min':min(sizes),'max':max(sizes),'median':statistics.median(sizes),'mean':statistics.mean(sizes),'zero_candidate_R':sizes.count(0),'top1_self_loop_R':self_top,'count_histogram':dict(sorted(collections.Counter(sizes).items())),'native_sample_categories':dict(categories)},'normalization':summary['normalization'],'verification':{'passed':True,'full_population_complete':True,'unique_query_order_checked':True,'one_candidate_list_reused':True,'independent_metrics_and_bounds_agree':True,'rdkit_version':'2024.03.3'}}
    result['invalid_serialization_diagnostics']={'affected_R':invalid_R,'unique_invalid_candidates':invalid_candidates,'raw_samples':invalid_samples,'policy':'Unparseable generated strings are retained as non-hit rank entries. No query/label deletion, no extra sampling. Exact raw-text deduplication for invalid strings; structural comparison unchanged for valid molecules.'}
    (run/'metrics_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    from report_metrics import finish
    finish(run)
    suffix='_test_vs_component_test' if meta.get('comparison_test_run') else '_at_K'
    plots=[n+suffix+'.png' for n in ['Hit','Recall','Acc','AllKnown']]
    assert all((run/p).stat().st_size>0 for p in plots)
    (run/'EVALUATION_COMPLETED.json').write_text(json.dumps({'unix':time.time(),'verification_passed':True,'split':meta.get('split','test'),'unique_R':len(queries),'unique_directed_labels':sum(degrees),'plots':plots},indent=2)+'\n')
    print(json.dumps({'metrics':metrics,'candidate_diagnostics':result['candidate_diagnostics']},indent=2))
if __name__=='__main__':main()
