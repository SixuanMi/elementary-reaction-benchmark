import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,json,gzip,csv,time,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np,torch
from torch.utils.data import Dataset
A=Path(__file__).resolve().parent;P=A.parent;C=Path(os.environ.get('NERF_VAL_CACHE', str(P/'cache_val_allh_rdkit20260301_v1')))
sys.path.insert(0,str(A))
sys.path.insert(0,str(P))
from pipeline import D,pair,sha,rdBase,TransformerDataset
N=351080;MAX_N=23

def write(path,v):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(path)
def pack(rows):
 torch.set_num_threads(1);arrays={};lengths=[]
 for i,row in enumerate(rows):
  
  try:feature=pair(row,{'R_unmapped_smiles':row['R_unmapped_smiles']})
  except Exception as e:raise RuntimeError('Encoding failed for '+row['sample_id']) from e
  n=len(feature['element']);assert n==int(row['n_atoms']) and 0<n<=MAX_N
  lengths.append(n)
  for k,v in feature.items():
   assert np.min(v)>=-32768 and np.max(v)<=32767
   if k not in arrays:arrays[k]=np.zeros((len(rows),MAX_N)+v.shape[1:],np.int16)
   arrays[k][i,:n]=v
 ids=[r['sample_id'].encode() for r in rows];assert max(map(len,ids))<=80
 return arrays,np.asarray(lengths,np.int16),np.asarray(ids,dtype='S80')

def allocate(path,total,example):
 path.mkdir(exist_ok=False);arrays={}
 for k,v in example[0].items():arrays[k]=np.lib.format.open_memmap(path/(k+'.npy'),mode='w+',dtype=np.int16,shape=(total,)+v.shape[1:])
 arrays['lengths']=np.lib.format.open_memmap(path/'lengths.npy',mode='w+',dtype=np.int16,shape=(total,))
 arrays['sample_ids']=np.lib.format.open_memmap(path/'sample_ids.npy',mode='w+',dtype='S80',shape=(total,))
 return arrays

def put(arrays,start,data):
 features,lengths,ids=data;end=start+len(lengths)
 for k,v in features.items():arrays[k][start:end]=v
 arrays['lengths'][start:end]=lengths;arrays['sample_ids'][start:end]=ids

def provenance(split='val'):
 files_json = D / 'FILES_SHA256.json'
 csv_path = D / f'{split}.csv.gz'
 h = sha(csv_path)
 if files_json.is_file():
  frozen = json.loads(files_json.read_text())['files']
  if f'{split}.csv.gz' in frozen:
   assert h == frozen[f'{split}.csv.gz']['sha256']
 source_hashes = {f: sha(P/f) for f in ['model.py','layer.py','preprocess.py','utils.py','optimization.py']}
 return {f'{split}_sha256': h, 'rdkit': rdBase.rdkitVersion, 'source_hashes': source_hashes, 'encoder_sha256': sha(Path(__file__)), 'upstream_audit_sha256': sha(A/'audit.py'), 'pipeline_sha256': sha(A/'pipeline.py')}

def main(split='val', out_dir=None, workers=4):
 target_dir = Path(out_dir) if out_dir else (P / f'cache_{split}_allh_rdkit20260301_v1')
 csv_path = D / f'{split}.csv.gz'
 prov = provenance(split)
 if (target_dir/'MANIFEST.json').exists():
  m = json.loads((target_dir/'MANIFEST.json').read_text())
  for file, h in m['files_sha256'].items(): assert sha(target_dir/file) == h
  write(A/f'{split.upper()}_CACHE_READY.json', {'cache': str(target_dir), 'rows': m['rows'], 'manifest_sha256': sha(target_dir/'MANIFEST.json'), 'reused': True}); return
 with gzip.open(csv_path, 'rt') as f:
  total_rows = sum(1 for _ in f) - 1
 tmp = Path(str(target_dir) + '.building'); assert not tmp.exists(), 'Incomplete cache exists; inspect before rebuilding'
 started = time.time(); arrays = None; completed = 0; count = 0; pending = {}; coverage = np.zeros(total_rows, dtype=np.bool_)
 with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool, gzip.open(csv_path, 'rt') as f:
  reader = csv.DictReader(f); exhausted = False
  while pending or not exhausted:
   while len(pending) < 8 and not exhausted:
    rows = []
    for _ in range(1024):
     row = next(reader, None)
     if row is None: exhausted = True; break
     rows.append(row)
    if rows:
     start = count; count += len(rows); assert count <= total_rows
     pending[pool.submit(pack, rows)] = (start, len(rows))
   if not pending: break
   done, _ = wait(pending, return_when=FIRST_COMPLETED)
   for future in done:
    start, size = pending.pop(future); data = future.result()
    if arrays is None: arrays = allocate(tmp, total_rows, data)
    assert not coverage[start:start+size].any(); put(arrays, start, data); coverage[start:start+size] = True; completed += size
   write(A/f'{split.upper()}_CACHE_PROGRESS.json', {'encoded': completed, 'read': count, 'total': total_rows, 'seconds': time.time()-started})
 assert count == completed == total_rows and coverage.all()
 for array in arrays.values(): array.flush()
 schema = {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()}; arrays.clear()
 files = {f.name: sha(f) for f in tmp.glob('*.npy')}
 write(tmp/'MANIFEST.json', {'complete': True, 'rows': total_rows, 'max_atoms': MAX_N, 'schema': schema, 'files_sha256': files, 'provenance': prov, 'seconds': time.time()-started, 'filtered_rows': 0})
 tmp.rename(target_dir); write(A/f'{split.upper()}_CACHE_READY.json', {'cache': str(target_dir), 'rows': total_rows, 'manifest_sha256': sha(target_dir/'MANIFEST.json'), 'reused': False}); print('CACHE_COMPLETE', split, total_rows, flush=True)

if __name__ == '__main__':
 import argparse
 ap = argparse.ArgumentParser()
 ap.add_argument('--split', choices=['train', 'val'], default='val')
 ap.add_argument('--out', default=None)
 ap.add_argument('--workers', type=int, default=4)
 a = ap.parse_args()
 main(a.split, a.out, a.workers)

class Cached(Dataset):
 def __init__(self,path=C):self.path=Path(path);self.manifest=json.loads((self.path/'MANIFEST.json').read_text());self.arrays=None
 def __len__(self):return self.manifest['rows']
 def __getstate__(self):return {**self.__dict__,'arrays':None}
 def __getitem__(self,i):
  if self.arrays is None:self.arrays={k:np.load(self.path/(k+'.npy'),mmap_mode='r') for k in self.manifest['schema']}
  n=int(self.arrays['lengths'][i]);feature={}
  for k,v in self.arrays.items():
   if k in ['lengths','sample_ids']:continue
   tensor=torch.from_numpy(np.array(v[i,:n],copy=True));feature[k]=tensor.bool() if ('aroma' in k or 'mask' in k) else tensor.long()
  return i,feature

def collate(items):return torch.tensor([i for i,f in items]),TransformerDataset.collate_fn([f for i,f in items])
def worker_init(_):torch.set_num_threads(1)
if __name__=='__main__':main()
