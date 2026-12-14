"""CPU-only bounded multiprocessing pipeline, RDKit2026.03.1 throughout."""
import argparse,csv,gzip,io,json,multiprocessing as mp,sqlite3,sys,time,itertools
from pathlib import Path
import numpy as np
import rdkit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils import r_only_adapter as adapter
from utils.quantum_features import DescriptorSource
NAMES=['mulliken_charge','d4_alpha','population_s','population_p','population_d','local_softness_plus','local_softness_minus']
SOURCE=None

def pack(x):
 b=io.BytesIO();np.savez_compressed(b,**x);return b.getvalue()
def unpack(b):
 with np.load(io.BytesIO(b),allow_pickle=False) as z:return {k:np.array(z[k]) for k in z.files}
def align(row):
 rid,r,p=row
 public=adapter.build_query_input(r);pair=adapter.align_archived_pair(r,p,public['smiles'])
 return rid,pair['R_bookkeeping_smiles'],pair['P_aligned_smiles']
def init_source(h5):
 global SOURCE
 SOURCE=DescriptorSource(h5)
def encode(task):
 rowid,r,train=task;x,prov=SOURCE.assemble(r);stats=np.zeros((3,8))
 if train:
  for j in range(8):
   v=x['node'][:,j][x['node_observed'][:,j]] if j<7 else x['mayer'][x['pair_observed']]
   v=v.astype('f8');stats[:,j]=(len(v),v.sum(),(v*v).sum())
 return rowid,pack(x),json.dumps(prov),stats

def normalize(task):
 rowid,b,mean,scale=task;x=unpack(b)
 x['node']=np.where(x['node_observed'],(x['node']-mean[:7])/scale[:7],0).astype('f4')
 x['mayer']=np.where(x['pair_observed'],(x['mayer']-mean[7])/scale[7],0).astype('f4')
 assert all(np.isfinite(v).all() for v in x.values())
 return pack(x),rowid

def main():
 p=argparse.ArgumentParser();p.add_argument('--split-dir',required=True);p.add_argument('--h5',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 assert rdkit.__version__=='2026.03.1',rdkit.__version__
 src=Path(a.split_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);began=time.time()
 def progress(phase,**kw):
  info=dict(phase=phase,unix=time.time(),elapsed_s=time.time()-began,**kw);t=out/'progress.tmp';t.write_text(json.dumps(info,indent=2));t.replace(out/'progress.json');print(json.dumps(info),flush=True)
 con=sqlite3.connect(out/'quantum.sqlite');con.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)');con.execute('CREATE TABLE features(r_smiles TEXT UNIQUE NOT NULL,arrays BLOB,provenance TEXT,in_train INTEGER NOT NULL,rid TEXT UNIQUE NOT NULL,split TEXT NOT NULL)');counts={}
 ctx=mp.get_context('spawn')
 with ctx.Pool(a.workers) as pool:
  for split in ['train','val','test']:
   n=0;progress('aligning',split=split,rows=n)
   with gzip.open(src/(split+'.csv.gz'),'rt') as f,(out/(split+'.txt')).open('w') as dest:
    rows=csv.DictReader(f)
    while True:
     batch=list(itertools.islice(rows,min(512,a.limit-n) if a.limit else 512))
     if not batch:break
     for rid,r,t in pool.map(align,[(x['R_endpoint_id'],x['R_smiles'],x['P_smiles']) for x in batch],chunksize=16):
      con.execute('INSERT OR IGNORE INTO features VALUES(?,NULL,NULL,?,?,?)',(r,int(split=='train'),rid,split))
      stored=con.execute('SELECT rid,split FROM features WHERE r_smiles=?',(r,)).fetchone();assert stored==(rid,split),(rid,stored)
      dest.write(r+'>>'+t+'|'+rid+'\n');n+=1
     con.commit()
     if n%10240==0:progress('aligning',split=split,rows=n)
     if a.limit and n>=a.limit:break
   counts[split]=n;progress('aligned',split=split,rows=n)
 total=con.execute('SELECT COUNT(*) FROM features').fetchone()[0];stats=np.zeros((3,8));done=0
 progress('features',completed_R=0,total_R=total)
 with ctx.Pool(a.workers,initializer=init_source,initargs=(a.h5,)) as pool:
  last=0
  while True:
   tasks=con.execute('SELECT rowid,r_smiles,in_train FROM features WHERE rowid>? ORDER BY rowid LIMIT 512',(last,)).fetchall()
   if not tasks:break
   for rowid,blob,prov,stat in pool.map(encode,tasks,chunksize=8):
    con.execute('UPDATE features SET arrays=?,provenance=? WHERE rowid=?',(blob,prov,rowid));stats+=stat;done+=1
   last=tasks[-1][0];con.commit();progress('features',completed_R=done,total_R=total)
 number,sums,squares=stats;mean=np.divide(sums,number,out=np.zeros(8),where=number>0);var=np.maximum(0,np.divide(squares,number,out=np.zeros(8),where=number>0)-mean**2);scale=np.sqrt(var);constant=scale<1e-8;scale[constant]=1
 with ctx.Pool(a.workers) as pool:
  last=0;done=0
  while True:
   batch=con.execute('SELECT rowid,arrays FROM features WHERE rowid>? ORDER BY rowid LIMIT 512',(last,)).fetchall()
   if not batch:break
   results=pool.map(normalize,[(i,b,mean,scale) for i,b in batch],chunksize=16)
   con.executemany('UPDATE features SET arrays=? WHERE rowid=?',results);last=batch[-1][0];done+=len(batch);con.commit()
   if done%10240==0:progress('normalizing',completed_R=done,total_R=total)
 manifest={'schema':'flower-quantum-seven-v1','ready':False,'preparation_complete':True,'smoke':bool(a.limit),'rdkit':rdkit.__version__,'node_features':NAMES,'normalizer_fit_split':'train','normalizer_weighting':'observed atoms/pairs of unique actual train R','mean':mean.tolist(),'scale':scale.tolist(),'constant_channels':constant.tolist(),'counts':counts,'h5':a.h5,'split_dir':a.split_dir,'workers':a.workers}
 con.execute('INSERT INTO metadata VALUES(?,?)',('manifest',json.dumps(manifest)));con.commit();con.close();(out/'PREPARATION.json').write_text(json.dumps(manifest,indent=2));progress('prepared',counts=counts,unique_R=total)
if __name__=='__main__':main()
