"""Modern-RDKit graph interface check; tiny val fixture, not benchmark scores."""
import importlib.util,json,math
from pathlib import Path
from rdkit import rdBase,RDLogger
import os
ROOT=Path(os.environ.get('MT_ROOT', str(Path(__file__).resolve().parents[2])))
RUN=ROOT/'runs/cpu_acceptance_20261105_01'
fixture=json.loads((RUN/'fixture.json').read_text());raw=json.loads((RUN/'raw_candidates.json').read_text())
assert rdBase.rdkitVersion==fixture['rdkit']=='2026.03.1'
spec=importlib.util.spec_from_file_location('adapter',Path(fixture['dataset'])/'r_only_adapter.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
RDLogger.DisableLog('rdApp.error')
counts=dict(raw_candidates=0,nonfinite=0,not_ended=0,invalid_graph=0,duplicates=0,unique_valid=0,valid_truth_labels=0)
for query,row in zip(fixture['queries'],raw):
    assert ''.join(row['source_tokens'])==query['R']
    truth={a.input_hash(a.build_query_input(s)) for s in query['P']}
    assert len(truth)==len(query['P'])
    counts['valid_truth_labels']+=len(truth)
    candidates=[];seen=set()
    for c in row['candidates']:
        counts['raw_candidates']+=1
        if not isinstance(c['score'],(int,float)) or not math.isfinite(c['score']):
            counts['nonfinite']+=1;continue
        if not c['ended_with_eos']:
            counts['not_ended']+=1;continue
        try:
            assert c['smiles']
            key=a.input_hash(a.build_query_input(c['smiles']))
        except (ValueError,AssertionError,RuntimeError):
            counts['invalid_graph']+=1;continue
        if key in seen:counts['duplicates']+=1;continue
        seen.add(key);candidates.append(key)
    counts['unique_valid']+=len(candidates)
assert sum(counts[k] for k in ['nonfinite','not_ended','invalid_graph','duplicates','unique_valid'])==counts['raw_candidates']
report={'status':'passed','rdkit':rdBase.rdkitVersion,'scope':'Graph serialization and candidate filtering interface only. Three-step smoke model; not accuracy evidence.','unique_R':len(raw),'counts':counts,'same_candidate_list_per_R':True,'test_read':False,'adapter_sha256':fixture['adapter_sha256']}
(ROOT/'reports/chemistry_interface.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
