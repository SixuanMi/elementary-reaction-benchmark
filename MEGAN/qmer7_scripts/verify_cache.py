import sys,json,time,gzip,resource
from pathlib import Path
import numpy as np
r=Path(sys.argv[1]);sys.path.insert(0,str(r/'code'));m=json.loads((r/'task_manifest.json').read_text());tr,va=m['train_rows'],m['val_rows']
from src.qmer.cache import QmerFeaturizer
from src.model.megan_utils import generate_batch
f=QmerFeaturizer();base=str(r/'data/qmer7/feat');out=Path(f.dir(base));release=f.validate_release(base)
assert release['scope']==m['scope'] and release['complete']
assert release['all_cached_gold_train_and_inference_masks_checked']
assert release['counts']=={'train':{'rows':tr,'pass':tr},'val':{'rows':va,'pass':va}}
with gzip.open(out/'rejected.jsonl.gz','rt') as h:assert h.read(1)==''
d=f.load(base);meta=d['reaction_metadata'];n=len(meta);steps=int(meta['n_samples'].sum())
assert n==tr+va and steps==m['expected_steps']
assert meta['record_id'].is_unique and np.array_equal(meta['reaction_ind'].to_numpy(),np.arange(n))
assert (meta['is_train'].iloc[:tr]==1).all() and (meta['is_train'].iloc[tr:]==0).all()
assert (meta['n_samples']>=1).all() and (meta['n_samples']<=24).all()
assert np.array_equal(meta['start_ind'].to_numpy(),np.r_[0,np.cumsum(meta['n_samples'].to_numpy())[:-1]])
for name,width in [('atom',24),('bond',576),('sample_data',5)]:
 a=d[name];assert a.shape==(steps,width);a.check_format(full_check=True)
v=f.get_actions_vocabulary(base);indices=np.unique([0,1,tr-1,tr,n-1,int(meta['n_samples'].idxmax())]);batch=generate_batch(indices,meta,f,d,v)
assert int(batch['target'].sum().item())==int(meta.iloc[indices]['n_samples'].sum())
result={'passed':True,'scope':m['scope'],'finished_unix':time.time(),'train_rows':tr,'val_rows':va,'steps':steps,'release_hashes_checked':True,'source_row_counts_and_offsets_checked':True,'all_cached_gold_masks_checked_during_build':True,'native_loader_passed':True,'native_batch_boundary_indices':indices.tolist(),'array_bytes':{k:int(d[k].data.nbytes+d[k].indices.nbytes+d[k].indptr.nbytes) for k in ['atom','bond','sample_data']},'verification_process_maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cache_dir':str(out),'benchmark_training_ready':False}
(r/'cache_acceptance.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
