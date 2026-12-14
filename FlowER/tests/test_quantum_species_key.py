import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.quantum_features import parse,key
class LookupRegression(unittest.TestCase):
 def test_charged_aromatic_oxygen_representation(self):
  query='[n]1[n-][c]2[c]3[c]1-[o+]-2-3'
  stored='[n]1[n-][c]2[c]3[c]1[O+]23'
  self.assertEqual(key(parse(query)),key(parse(stored)))
  a,b=parse(query),parse(stored)
  match=a.GetSubstructMatch(b)
  self.assertEqual(len(match),6)
  for i,j in enumerate(match):
   x,y=b.GetAtomWithIdx(i),a.GetAtomWithIdx(j)
   self.assertEqual((x.GetAtomicNum(),x.GetFormalCharge(),x.GetIsotope(),x.GetNumRadicalElectrons()),(y.GetAtomicNum(),y.GetFormalCharge(),y.GetIsotope(),y.GetNumRadicalElectrons()))
if __name__=='__main__':unittest.main()
