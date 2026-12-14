"""Full cache consistency release checks, CPU only; no GPU benchmark."""
import argparse,io,json,sqlite3,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('data');a=p.parse_args();r=Path(a.data)
m=json.loads((r/'PREPARATION.json').read_text());assert not m['smoke']
assert m['counts']=={'train':2808778,'val':351080,'test':351114}
con=sqlite3.connect(r/'quantum.sqlite');seen=set();counts={};fallbacks=0
for smi,blob,prov,train in con.execute('SELECT r_smiles,arrays,provenance,in_train FROM features'):
 with np.load(io.BytesIO(blob),allow_pickle=False) as z:
  n=len(z['node']);assert z['node'].shape==z['node_observed'].shape==(n,7)
  assert all(np.isfinite(z[k]).all() for k in z.files)
  for k in ['mayer','pair_observed','same_fragment']:
   assert z[k].shape==(n,n) and np.allclose(z[k],z[k].T,atol=1e-6)
  assert not np.any(z['pair_observed'] & ~z['same_fragment'])
  assert np.all(z['node'][~z['node_observed']]==0)
  assert np.all(z['mayer'][~z['pair_observed']]==0)
 provenance=json.loads(prov);dest=[i for entry in provenance for i,j in entry['input_to_species_atom']]
 assert sorted(dest)==list(range(n));fallbacks+=sum(x['review_fallback'] for x in provenance);seen.add(smi)
for split in ['train','val','test']:
 count=0;h=hashlib.sha256()
 with (r/(split+'.txt')).open('rb') as f:
  for line in f:
   h.update(line);r_smi=line.decode().split('>>')[0];assert r_smi in seen;count+=1
 assert count==m['counts'][split];counts[split]={'rows':count,'sha256':h.hexdigest()}
report={'passed':True,'counts':counts,'unique_R':len(seen),'review_fallback_fragment_instances':fallbacks,'scope':'All prepared arrays, masks, mappings, native input cache coverage and counts. Archived-pool provenance limitation remains documented; no claim of R-only geometry generation.'}
(r/'CACHE_VERIFICATION.json').write_text(json.dumps(report,indent=2))
m.update(ready=True,verification='CACHE_VERIFICATION.json');con.execute("UPDATE metadata SET value=? WHERE key='manifest'",(json.dumps(m),));con.commit();con.close()
p=r/'PREPARATION.tmp';p.write_text(json.dumps(m,indent=2));p.replace(r/'PREPARATION.json');print(json.dumps(report),flush=True)
