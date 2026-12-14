"""R-only descriptor assembly. No product, reaction ID or labels accepted.
One fixed conformer per isolated fragment: minimum q0 energy among qc_status=0;
if unavailable, minimum non-error record, masking reviewed Mulliken/Mayer.
This deterministic archived-pool policy does NOT certify R-only pool provenance.
"""
import h5py,numpy as np
from rdkit import Chem
PS=Chem.SmilesParserParams();PS.removeHs=False

def parse(s):
 m=Chem.MolFromSmiles(s,PS)
 if m is None:raise ValueError('Invalid graph')
 return m

def key(m):
 m=Chem.Mol(m);Chem.RemoveStereochemistry(m)
 for a in m.GetAtoms():a.SetAtomMapNum(0)
 return Chem.MolToSmiles(m,isomericSmiles=True,allHsExplicit=True)

class DescriptorSource:
 def __init__(self,path):
  self.h=h5py.File(path,'r');self.s=self.h['species'];self.c=self.h['conformers']
  assert self.h.attrs['features_complete']
  # Canonical SMILES are runtime-dependent, not cross-version identifiers.
  # Canonicalize BOTH source and query graphs in the current RDKit runtime.
  # Fail on collisions rather than silently selecting another species' features.
  self.index={};self.lookup_audit={'species':0,'rewritten_keys':0}
  for i,v in enumerate(self.s['canonical_smiles'][:]):
   original=v.decode();runtime_key=key(parse(original))
   if runtime_key in self.index:
    raise ValueError('Runtime canonicalization collision between species '+str((self.index[runtime_key],i)))
   self.index[runtime_key]=i
   self.lookup_audit['species']+=1
   self.lookup_audit['rewritten_keys']+=int(runtime_key!=original)
  print('QUANTUM_SPECIES_INDEX',self.lookup_audit,flush=True)
  # Small metadata arrays stay in RAM; avoid repeated network HDF5 scalar reads.
  self.meta={k:self.c[k][:] for k in ['qc_status','energy_Eh','atom_offsets','bond_offsets','feature_status','fukui_available','global_softness_Eh_inv']}
  self.conformer_offsets=self.s['conformer_offsets'][:]
 def close(self):self.h.close()
 def assemble(self,r_smiles):
  r=parse(r_smiles);n=r.GetNumAtoms()
  assert sorted(a.GetAtomMapNum() for a in r.GetAtoms())==list(range(1,n+1))
  node=np.zeros((n,7),dtype='f4');nm=np.zeros((n,7),bool)
  pair=np.zeros((n,n),dtype='f4');pm=np.zeros((n,n),bool);same=np.zeros((n,n),bool);records=[]
  for frag in Chem.GetMolFrags(r,asMols=True,sanitizeFrags=True):
   sid=self.index[key(frag)];a,b=self.conformer_offsets[sid:sid+2]
   status=self.meta['qc_status'][a:b];energy=self.meta['energy_Eh'][a:b]
   good=np.flatnonzero((status==0)&np.isfinite(energy));fallback=False
   if not len(good):good=np.flatnonzero((status!=2)&np.isfinite(energy));fallback=True
   if not len(good):raise ValueError('No usable conformer for species '+str(sid))
   row=int(a+good[np.argmin(energy[good])])
   reference=parse(self.s['canonical_aam_smiles'][sid].decode());target=Chem.Mol(frag)
   for mol in [reference,target]:
    Chem.RemoveStereochemistry(mol)
   match=reference.GetSubstructMatch(target,useChirality=False)
   assert len(match)==frag.GetNumAtoms()==reference.GetNumAtoms()
   order=[];dest=[]
   for i,j in enumerate(match):
    x=frag.GetAtomWithIdx(i);y=reference.GetAtomWithIdx(j)
    assert (x.GetAtomicNum(),x.GetIsotope(),x.GetFormalCharge(),x.GetNumRadicalElectrons())==(y.GetAtomicNum(),y.GetIsotope(),y.GetFormalCharge(),y.GetNumRadicalElectrons())
    dest.append(x.GetAtomMapNum()-1);order.append(y.GetAtomMapNum()-1)
   u,v=map(int,self.meta['atom_offsets'][row:row+2]);bu,bv=map(int,self.meta['bond_offsets'][row:row+2])
   q=self.c['atomic_charge'][u:v];alpha=self.c['atomic_polarizability_d4_au'][u:v]
   spd=self.c['mulliken_population_spd'][u:v];f=self.c['fukui'][u:v];soft=self.meta['global_softness_Eh_inv'][row]
   values=np.column_stack([q,alpha,spd,f*soft]);observed=np.isfinite(values)
   fs=self.meta['feature_status'][row];fa=self.meta['fukui_available'][row]
   observed[:,0]&=not fallback;observed[:,1]&=fs[0]==0;observed[:,2:5]&=fs[1]==0
   observed[:,5]&=bool(fa[0]) and fs[3]==0;observed[:,6]&=bool(fa[1]) and fs[3]==0
   node[dest]=np.where(observed,values,0)[order];nm[dest]=observed[order]
   w=self.c['bond_order'][bu:bv].reshape(v-u,v-u);w=w[np.ix_(order,order)]
   assert np.allclose(w,w.T,atol=1e-6,equal_nan=True)
   wm=np.isfinite(w)&~np.eye(len(dest),dtype=bool)&(not fallback)
   ix=np.ix_(dest,dest);pair[ix]=np.where(wm,w,0);pm[ix]=wm;same[ix]=True
   records.append({'species_row':int(sid),'conformer_row':row,'review_fallback':fallback,'input_to_species_atom':list(zip(dest,order))})
  return {'node':node,'node_observed':nm,'mayer':pair,'pair_observed':pm,'same_fragment':same},records
