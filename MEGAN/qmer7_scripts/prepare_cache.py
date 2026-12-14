"""Bijective recoding of an accepted cache, with fresh replay and training tests."""
import os,json,hashlib,shutil,subprocess,sys,time,gc
from pathlib import Path
import numpy as np
from scipy import sparse
R=Path(__file__).resolve().parent
B=R.parent.parent
OLD=B/'runs/full_cache_20cpu_20261109_v2'
from src.qmer.core import make_vocab
from src.feat import ORDERED_ATOM_OH_KEYS
from qmer_prepare import tupled,sha,write
audit=json.loads((B/'runs/wide_elements_precheck_20261113/coverage.json').read_text())
assert audit['limit_rows']==0 and 'completed_unix' in audit
assert all(d['counts']['rows']==d['counts'].get('pass',0) for d in audit['datasets'].values()), 'Unresolved representation/action failure'
assert audit['datasets']['ood_size']['counts']['rows']==64427
assert audit['datasets']['ood_element']['counts']['rows']==62436
old=OLD/'data/qmer7/feat/qmer7_explicit_for_default_24_dfs'
out=R/'data/qmer7/feat/qmer7_explicit_for_default_24_dfs'
release=json.loads((old/'release.json').read_text())
assert release['complete'] and release['scope']=='full'
for n,h in release['hashes'].items():assert sha(old/n)==h,n
props=json.loads((OLD/'audit/properties.json').read_text())
from src.feat.graph_features import ATOM_PROPS
newprops=json.loads(json.dumps(props));newprops['atom']['atomic_num']=ATOM_PROPS['atomic_num']
actions=[tupled(a) for a in json.loads((old/'all_actions.json').read_text())]
ov=make_vocab(props,actions);nv=make_vocab(newprops,actions)
assert ov['action_tuples']==nv['action_tuples']
keys=[k for k in ORDERED_ATOM_OH_KEYS if k in ov['prop2oh']['atom']]
od=[len(ov['prop2oh']['atom'][k])+1 for k in keys];nd=[len(nv['prop2oh']['atom'][k])+1 for k in keys]
lut=np.arange(np.prod(od),dtype=np.int64)
decoded=np.array(np.unravel_index(lut,od));new=decoded.copy()
for i,k in enumerate(keys):
 mapping=np.array([0]+[nv['prop2oh']['atom'][k][value] for value in ov['props']['atom'][k]])
 new[i]=mapping[decoded[i]]
lut=np.ravel_multi_index(new,nd)
assert len(np.unique(lut))==len(lut) and lut[0]==0
roundtrip=np.array(np.unravel_index(lut,nd))
for i,k in enumerate(keys):
 inv={newid:oldid for oldid,newid in enumerate([0]+[nv['prop2oh']['atom'][k][value] for value in ov['props']['atom'][k]])}
 assert np.array_equal(np.array([inv[int(a)] for a in roundtrip[i]]),decoded[i])
out.mkdir(parents=True,exist_ok=False)
for n in ['adj.npz','sample_data.npz','metadata.csv','all_actions.json','info.json','cache_config.json','rejected.jsonl.gz']:
 shutil.copy2(old/n,out/n)
a=sparse.load_npz(old/'nodes.npz');assert a.shape==(23607331,24)
for start in range(0,len(a.data),2000000):
 vals=a.data[start:start+2000000];assert vals.min()>=0 and vals.max()<len(lut)
 a.data[start:start+2000000]=lut[vals]
sparse.save_npz(out/'nodes.npz',a);del a;gc.collect()
write(out/'prop2oh.json',{**nv['props'],'atom_2oh':nv['prop2oh']['atom'],'bond_2oh':nv['prop2oh']['bond']})
for n in ['adj.npz','sample_data.npz','metadata.csv','all_actions.json']:assert sha(old/n)==sha(out/n)
release['hashes']={n:sha(out/n) for n in release['hashes']}
release['recoding']={'source_release_sha256':sha(old/'release.json'),'source_cache':str(old),'all_possible_old_feature_codes_bijective':True,'only_atomic_number_category_changed':True,'action_ids_targets_bonds_metadata_unchanged':True,'mask_equivalence':'Only nonzero atomic category IDs relabeled. Node existence and all actions unchanged; inherited full gold-mask acceptance. Fresh replay and native-loader checks additionally required.'}
write(out/'release.json',release)
auditdir=R/'audit';auditdir.mkdir()
for n in ['fit.json','cache_config.json','actions.json']:shutil.copy2(OLD/'audit'/n,auditdir/n)
write(auditdir/'properties.json',nv['props'])
(auditdir/'train_audit').mkdir();shutil.copy2(OLD/'audit/train_audit/summary.json',auditdir/'train_audit/summary.json')
release['source_audit_hashes']=release['audit_hashes']
release['audit_hashes']={n:sha(auditdir/n) for n in ['properties.json','actions.json','train_audit/summary.json']}
release['endpoint_audit_scope']='Inherited physical graphs; exhaustive feature-code bijection preserves endpoint identities; no new full endpoint replay claimed.'
write(out/'release.json',release)
env=os.environ.copy();env['QMER_PILOT']='1'
pilot=R/'pilot_data/qmer7/feat/qmer7_explicit_for_default_24_dfs'
subprocess.run([sys.executable,str(R/'code/qmer_build_cache.py'),'--audit',str(auditdir),'--source',release['source'],'--out',str(pilot),'--workers','4','--pilot','64'],check=True,env=env)
env['DATA_DIR']=str(R/'pilot_data');env['CUDA_VISIBLE_DEVICES']=''
subprocess.run([sys.executable,str(R/'preflight.py')],check=True,env=env)
subprocess.run([sys.executable,str(R/'verify_cache.py'),str(R)],check=True)
write(R/'cpu_preparation_complete.json',{'passed':True,'finished_unix':time.time(),'input_width_before':21,'input_width_after':46,'element_categories':nv['props']['atom']['atomic_num'],'old_and_new_full_cache_features_bijective':True,'native_loader_and_training_resume_preflight_passed':True})
