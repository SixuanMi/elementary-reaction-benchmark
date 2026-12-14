import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from model.quantum_condition import QuantumCondition
class QuantumTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(42);self.m=QuantumCondition(16)
  n=5;self.valid=torch.tensor([[1,1,1,1,0]],dtype=torch.bool)
  q=torch.randn(1,n,7);mask=torch.ones_like(q,dtype=torch.bool);mask[:,2,5:]=False;q[:,2,5:]=float('nan')
  w=torch.randn(1,n,n);w=(w+w.transpose(1,2))/2
  self.x=[q,mask,w,torch.ones_like(w,dtype=torch.bool),torch.ones_like(w,dtype=torch.bool),self.valid]
 def test_zero_init_and_gradients(self):
  a,b=self.m(*self.x);self.assertEqual(a.abs().sum().item()+b.abs().sum().item(),0)
  (a.sum()+b.sum()).backward()
  self.assertGreater(self.m.node[-1].weight.grad.abs().sum().item(),0)
  self.assertGreater(self.m.pair[-1].weight.grad.abs().sum().item(),0)
 def test_permutation_and_padding(self):
  for block in [self.m.node,self.m.pair]:torch.nn.init.normal_(block[-1].weight)
  a,b=self.m(*self.x);p=torch.tensor([2,0,3,1,4]);x=self.x
  aa,bb=self.m(x[0][:,p],x[1][:,p],x[2][:,p][:,:,p],x[3][:,p][:,:,p],x[4][:,p][:,:,p],x[5][:,p])
  torch.testing.assert_close(aa,a[:,p]);torch.testing.assert_close(bb,b[:,p][:,:,p])
  self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
  self.assertEqual(a[:,-1].abs().sum().item()+b[:,-1].abs().sum().item()+b[:,:,-1].abs().sum().item(),0)
 def test_observed_zero_differs_from_missing(self):
  for block in [self.m.node,self.m.pair]:torch.nn.init.normal_(block[-1].weight)
  x=self.x;x[0]=torch.zeros_like(x[0]);x[1]=torch.ones_like(x[1]);a,_=self.m(*x)
  x[1]=torch.zeros_like(x[1]);b,_=self.m(*x);self.assertGreater((a-b).abs().sum().item(),0)
if __name__=='__main__':unittest.main()
