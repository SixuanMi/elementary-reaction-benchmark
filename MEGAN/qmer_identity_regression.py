"""Identity boundary regressions; no model/beam modification."""
import os,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT',str(root))
from rdkit import Chem
from src.qmer.core import identity,public,make_vocab,replay

def main(w,out):
 w=Path(w);out=Path(out);out.mkdir(exist_ok=True,parents=True)
 rows=json.loads((w/'runs/gate_review_20261107/failure_rows.json').read_text())
 checks=0
 for row in rows:
  for side in ['R_smiles','P_smiles']:
   mol=public.parse(row[side]);key=identity(mol)
   assert identity(public.parse(key))==key
   variants=[Chem.Mol(mol),Chem.RenumberAtoms(mol,list(reversed(range(mol.GetNumAtoms()))))]
   for x in variants:
    for i,a in enumerate(x.GetAtoms()):a.SetAtomMapNum(301+7*i)
    assert identity(x)==key
    assert identity(public.parse(Chem.MolToSmiles(x,canonical=False,allHsExplicit=True)))==key
    checks+=1
 negatives=[('C=O.[H][H]','C=O'),('O.O','O'),('CC.O','CC.O.N'),('[13CH4]','C'),('[NH4+]','N'),('CCO','COC'),('[H][H].[H][H]','[H][H]')]
 for a,b in negatives:assert identity(public.parse(a))!=identity(public.parse(b)),(a,b)
 assert identity(public.parse('O'))==identity(public.parse('[H]O[H]'))
 # Invalid pentavalent carbon constructed without parsing: the new path must reject it.
 m=Chem.RWMol();c=m.AddAtom(Chem.Atom(6))
 for i in range(5):h=m.AddAtom(Chem.Atom(1));m.AddBond(c,h,Chem.BondType.SINGLE)
 try:identity(m)
 except Exception:pass
 else:raise AssertionError('invalid pentavalent carbon accepted')
 result={'endpoint_cases':24,'map_traversal_checks':checks,'idempotence':True,'distinct_negative_pairs':len(negatives),'implicit_explicit_water_equal':True,'invalid_valence_rejected':True}
 (out/'identity_regressions.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main(*sys.argv[1:])
