"""Prepare paired native text and shared R-only SQLite cache. CPU-only.
--limit is a smoke preparation, and NEVER marks its cache training-ready.
Full run is intentionally explicit, output directory must be new.
"""
import argparse,csv,gzip,hashlib,importlib.util,io,json,sqlite3,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.quantum_features import DescriptorSource
NAMES=['mulliken_charge','d4_alpha','population_s','population_p','population_d','local_softness_plus','local_softness_minus']
def pack(x):
 b=io.BytesIO();np.savez_compressed(b,**x);return b.getvalue()
def unpack(b):
 with np.load(io.BytesIO(b),allow_pickle=False) as z:return {k:np.array(z[k]) for k in z.files}
def main():
 p=argparse.ArgumentParser();p.add_argument('--split-dir',required=True);p.add_argument('--h5',required=True);p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 src=Path(a.split_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 from utils import r_only_adapter as adapter
 db=sqlite3.connect(out/'quantum.sqlite');db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)');db.execute('CREATE TABLE features(r_smiles TEXT PRIMARY KEY, arrays BLOB, provenance TEXT, in_train INTEGER)')
 source=DescriptorSource(a.h5);counts={};ids={}
 for split in ['train','val','test']:
  count=0;seen=set()
  with gzip.open(src/(split+'.csv.gz'),'rt') as f,(out/(split+'.txt')).open('w') as dest:
   for row in csv.DictReader(f):
    public=adapter.build_query_input(row['R_smiles'])
    pair=adapter.align_archived_pair(row['R_smiles'],row['P_smiles'],public['smiles'])
    r=pair['R_bookkeeping_smiles'];t=pair['P_aligned_smiles'];rid=row['R_endpoint_id'];seen.add(rid)
    existing=db.execute('SELECT in_train FROM features WHERE r_smiles=?',(r,)).fetchone()
    if existing is None:
     features,provenance=source.assemble(r);db.execute('INSERT INTO features VALUES(?,?,?,?)',(r,pack(features),json.dumps(provenance),int(split=='train')))
    elif split=='train':db.execute('UPDATE features SET in_train=1 WHERE r_smiles=?',(r,))
    dest.write(r+'>>'+t+'|'+rid+'\n');count+=1
    if count%10000==0:db.commit();print(split,count,flush=True)
    if a.limit and count>=a.limit:break
  db.commit();counts[split]=count;ids[split]=seen
 assert not(ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
 # Standardize only observed values from unique TRAIN reactants. Keep the d
 # channel, explicitly scale constant channels by 1 (no tiny-epsilon explosion).
 sums=np.zeros(8);squares=np.zeros(8);numbers=np.zeros(8)
 for (blob,) in db.execute('SELECT arrays FROM features WHERE in_train=1'):
  x=unpack(blob)
  for j in range(8):
   v=x['node'][:,j][x['node_observed'][:,j]] if j<7 else x['mayer'][x['pair_observed']]
   v=v.astype('f8');sums[j]+=v.sum();squares[j]+=(v*v).sum();numbers[j]+=len(v)
 mean=np.divide(sums,numbers,out=np.zeros(8),where=numbers>0);var=np.maximum(0,np.divide(squares,numbers,out=np.zeros(8),where=numbers>0)-mean**2);scale=np.sqrt(var);constant=scale<1e-8;scale[constant]=1
 # Stable rowid iteration while updating blobs; no large matrix cache in RAM.
 last=0
 while True:
  row=db.execute('SELECT rowid,arrays FROM features WHERE rowid>? ORDER BY rowid LIMIT 1',(last,)).fetchone()
  if row is None:break
  last,blob=row;x=unpack(blob);x['node']=np.where(x['node_observed'],(x['node']-mean[:7])/scale[:7],0).astype('f4');x['mayer']=np.where(x['pair_observed'],(x['mayer']-mean[7])/scale[7],0).astype('f4')
  assert all(np.isfinite(v).all() for v in x.values());db.execute('UPDATE features SET arrays=? WHERE rowid=?',(pack(x),last))
  if last%10000==0:db.commit()
 manifest={'schema':'flower-quantum-seven-v1','ready':False,'preparation_complete':True,'smoke':bool(a.limit),'node_features':NAMES,'normalizer_fit_split':'train','normalizer_weighting':'observed atoms/pairs of unique actual train R','mean':mean.tolist(),'scale':scale.tolist(),'constant_channels':constant.tolist(),'counts':counts,'h5':a.h5,'split_dir':a.split_dir,'release_gate':'Full cache verification required before ready=true; user waived pre-run GPU tests. Archived-pool provenance limitation must remain disclosed.'}
 db.execute('INSERT INTO metadata VALUES(?,?)',('manifest',json.dumps(manifest)));db.commit();db.close();source.close();(out/'PREPARATION.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
