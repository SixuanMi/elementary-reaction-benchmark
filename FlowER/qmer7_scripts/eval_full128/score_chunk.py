from pathlib import Path
import os,ast,json,collections,hashlib,statistics,sys,time,math
from functools import lru_cache
from rdkit import Chem,rdBase
run=Path(os.environ['SCORE_CHUNK']);sys.path.insert(0,str(Path(__file__).resolve().parent))
from set_metrics import evaluate_queries,self_test
self_test()
ps=Chem.SmilesParserParams();ps.removeHs=False;ps.sanitize=True
INVALID_PREFIX='INVALID_SMILES:'
def normalize(s):
    m=Chem.MolFromSmiles(s,ps);assert m is not None,'Unparseable molecule'
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True,allHsExplicit=True)
def state(x):return (x.GetAtomicNum(),x.GetIsotope(),x.GetFormalCharge(),x.GetNumRadicalElectrons(),x.GetNumExplicitHs(),x.GetNumImplicitHs())
@lru_cache(maxsize=2048)
def prepared_graph(s):
    if s.startswith(INVALID_PREFIX):return None
    mol=Chem.MolFromSmiles(s,ps)
    if mol is None:return None
    try:
        Chem.Kekulize(mol,clearAromaticFlags=True)
    except Exception:return None
    signature=(mol.GetNumAtoms(),mol.GetNumBonds(),tuple(sorted(collections.Counter(state(a) for a in mol.GetAtoms()).items())),tuple(sorted(collections.Counter(str(b.GetBondType()) for b in mol.GetBonds()).items())))
    return mol,signature
def equivalent(a,b):
    if a==b:return True
    aa,bb=prepared_graph(a),prepared_graph(b)
    if aa is None or bb is None or aa[1]!=bb[1]:return False
    am,bm=aa[0],bb[0]
    return any(all(state(am.GetAtomWithIdx(j))==state(bm.GetAtomWithIdx(i)) for i,j in enumerate(match)) and all(am.GetBondBetweenAtoms(match[e.GetBeginAtomIdx()],match[e.GetEndAtomIdx()]).GetBondType()==e.GetBondType() for e in bm.GetBonds()) for match in am.GetSubstructMatches(bm,uniquify=False,maxMatches=10000))
groups=json.loads((run/'queries_and_labels.json').read_text());meta=json.loads((run/'PREPARATION.json').read_text())
raw=(run/'native_predictions.txt').read_text().splitlines();assert len(raw)==len(groups)==meta['selected_unique_R']
records=[];metric_inputs=[];native_counts=collections.Counter();isotope_queries=0
for g,line in zip(groups,raw):
    prepared_graph.cache_clear()
    vals=line.split('|');assert len(vals)==3
    counts,not_sym,preds=ast.literal_eval(vals[0]),int(vals[1]),ast.literal_eval(vals[2])
    assert sum(counts)==128 and all(v>=0 for v in counts)
    for key,v in zip(['matches_R_placeholder','other_valid_conserved','valid_nonconserved','invalid_conserved','invalid_nonconserved'],counts):native_counts[key]+=v
    rkey=normalize(g['representative_R_smiles']);assert equivalent(rkey,normalize(g['query']['R_unmapped_smiles']))
    isotope_queries+=any(a.GetIsotope() for a in Chem.MolFromSmiles(g['representative_R_smiles'],ps).GetAtoms())
    labels={}
    for label in g['labels']:
        key=normalize(label['P_smiles']);assert equivalent(key,normalize(label['P_unmapped_smiles']))
        assert not any(equivalent(key,other) for other in labels),'Distinct endpoint IDs collapse under chemical comparator'
        labels[key]=label['P_endpoint_id']
    merged={};invalid_serializations=[]
    for smi,count,conserved in preds:
        assert conserved is True and isinstance(count,int) and count>0
        try:
            key=normalize(smi)
            if Chem.MolFromSmiles(key,ps) is None:raise ValueError('Normalized SMILES failed round-trip parsing')
        except (AssertionError,ValueError,RuntimeError) as error:
            # Preserve failed generated output as a non-hit occupying a rank;
            # do not drop the query, promote lower ranks or generate replacement samples.
            key=INVALID_PREFIX+smi
            invalid_serializations.append({'raw_smiles':smi,'sample_count':count,'reason':str(error)})
        # Canonical SMILES normally suffices; retain the existing exact Kekule graph equivalence fallback.
        same=next((other for other in merged if equivalent(key,other)),None)
        canonical=min(key,same) if same else key
        if same and same!=canonical:merged[canonical]=merged.pop(same)
        merged[canonical]=merged.get(canonical,0)+count
    ranked=sorted(merged.items(),key=lambda kv:(-kv[1],kv[0]))
    assert sum(c for _,c in ranked)==counts[0]+counts[1]
    candidates=[];symbols=[]
    for rank,(key,count) in enumerate(ranked,1):
        hits=[pid for lab,pid in labels.items() if equivalent(key,lab)];assert len(hits)<=1
        # Matching is done only after the fixed, label-independent ranking is finalized.
        symbol=hits[0] if hits else 'unmatched:'+hashlib.sha256(key.encode()).hexdigest()
        symbols.append(symbol)
        candidates.append({'rank':rank,'smiles':key,'sample_count':count,'frequency_over_128':count/128,'matched_P_endpoint_id':hits[0] if hits else None,'unchanged_R':equivalent(key,rkey),'parseable':not key.startswith(INVALID_PREFIX)})
    assert len(symbols)==len(set(symbols))
    metric_inputs.append({'labels':list(labels.values()),'candidates':symbols})
    records.append({'query_index':g['query_index'],'R_endpoint_id':g['query']['R_endpoint_id'],'R_smiles':rkey,'d':len(labels),'known_P_endpoint_ids':list(labels.values()),'known_P_smiles':list(labels),'candidate_count':len(candidates),'candidates':candidates,'native_sample_categories':counts,'native_non_symmetric_unique_matrices':not_sym,'invalid_serializations':invalid_serializations})
metrics=evaluate_queries(metric_inputs,meta['K'])
for row in metrics:
    for name in ['Recall','Hit','Acc','AllKnown']:assert 0<=row[name]<=row[name+'_upper']+1e-12
for a,b in zip(metrics,metrics[1:]):assert all(a[n]<=b[n]+1e-12 for n in ['Recall','Hit','Acc','AllKnown'])
with (run/'candidate_lists.jsonl').open('w') as f:
    for r in records:f.write(json.dumps(r)+'\n')
cs=[r['candidate_count'] for r in records]
summary={'completed_unix':time.time(),'preparation':meta,'normalization':'Source endpoint IDs define R and P labels; remove atom maps and stereochemistry, preserve explicit H/isotopes/charges/radicals, RDKit canonical graph with exact Kekule-equivalence fallback. Candidate order is frequency desc then canonical SMILES asc. No ties expand K.','rdkit_version':rdBase.rdkitVersion,'isotope_queries':isotope_queries,'one_generation_per_R':True,'actual_generations':len(groups),'metrics':metrics,'candidate_diagnostics':{'min':min(cs),'median':statistics.median(cs),'mean':statistics.mean(cs),'max':max(cs),'histogram':dict(sorted(collections.Counter(cs).items())),'zero_candidate_queries':sum(c==0 for c in cs),'queries_top1_unchanged_R':sum(bool(r['candidates']) and r['candidates'][0]['unchanged_R'] for r in records),'native_sample_categories_total':dict(native_counts),'total_samples':len(groups)*128},'caveat':'One disjoint chunk of the confirmed full ID/OOD population. True labels never passed to sampler. Original decoder and conservation filter retained. Do not use this subset to tune checkpoint or generation settings.'}
(run/'metrics_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(run/'SCORING_REPAIR_AUDIT.json').write_text(json.dumps({'version':2,'invalid_policy':'Unparseable generated SMILES retained as non-hit rank entries, exact raw text deduplication, frequency descending and fixed lexical tie-break; no extra samples or dropped R/labels. Valid candidate chemical comparator unchanged; invariant prefilter/cache only.','affected_R':sum(bool(r['invalid_serializations']) for r in records),'invalid_serialized_unique_candidates':sum(len(r['invalid_serializations']) for r in records),'invalid_serialized_sample_count':sum(x['sample_count'] for r in records for x in r['invalid_serializations'])},indent=2)+'\n')
print(json.dumps({'metrics':metrics,'candidate_diagnostics':summary['candidate_diagnostics']},indent=2))
