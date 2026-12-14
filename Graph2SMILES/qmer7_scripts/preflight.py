import ast,functools,json,math,os,re,sys,tempfile
from pathlib import Path
R=Path(sys.argv[1]);sys.path.insert(0,str(R));sys.path.insert(0,str(R/'repo'))
import torch,train
from utils.train_utils import NoamLR
from formal_common import write_json,sha256
c=json.loads((R/'config.json').read_text());a=train.get_train_parser().parse_args(c['train_args'])
assert a.max_steps==199999 and a.seed==c['seed'] and not a.load_from
assert a.train_batch_size==16384 and a.accumulation_count==4 and not a.enable_amp
assert a.save_iter==1250 and a.eval_iter==500 and c['full_validation_steps']==[]
t=(R/'repo/train.py').read_text()
assert 'total_step = 0' in t and '50048' not in t and 'scheduler._step_count =' not in t
torch.set_num_threads(1);torch.manual_seed(a.seed)
m=torch.nn.Linear(2,2);o=torch.optim.AdamW(m.parameters(),lr=2,betas=(.9,.998),eps=1e-9,weight_decay=0)
s=NoamLR(o,256,2000)
initial_lr=o.param_groups[0]['lr']
assert math.isclose(initial_lr,.125*2000**-1.5,rel_tol=1e-12)
x=torch.ones(1,2);m(x).sum().backward();o.step();s.step();o.zero_grad()
with tempfile.TemporaryDirectory(dir=R) as tmp:
 out=Path(tmp);(out/'checkpoints').mkdir();(out/'training_states').mkdir()
 fn=next(n for n in ast.parse((R/'train_gpu.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='save')
 env=dict(functools=functools,torch=torch,Path=Path,os=os,re=re,orig_save=torch.save,R=out,CFG={'full_validation_steps':[]},state=dict(phase='training',optimizer_updates=1,native_step=0),last_saved_step=0,phase=lambda name:None,write_json=write_json,sha256=sha256)
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'checkpoint_writer','exec'),env)
 payload=dict(args=a,vocab_sha256='test',state_dict=m.state_dict(),training_state=dict(optimizer=o.state_dict(),scheduler=s.state_dict(),torch_rng=torch.get_rng_state(),global_step=1250))
 env['save'](payload,out/'checkpoints/model.1250_0.pt')
 weights=torch.load(out/'checkpoints/model.1250_0.pt',map_location='cpu');full=torch.load(out/'training_states/step_001250.pt',map_location='cpu')
 assert 'training_state' not in weights and full['training_state']['cumulative_actual_optimizer_updates']==1
 m2=torch.nn.Linear(2,2);m2.load_state_dict(full['state_dict']);o2=torch.optim.AdamW(m2.parameters(),lr=2);s2=NoamLR(o2,256,2000)
 from resume_helpers import restore_optimizer
 restore_optimizer(o2,s2,full['training_state'])
 for mod,opt,sch in [(m,o,s),(m2,o2,s2)]:
  mod(x).square().sum().backward();opt.step();sch.step();opt.zero_grad()
 assert all(torch.equal(p,q) for p,q in zip(m.parameters(),m2.parameters()))
for p in c['input_hashes']: assert Path(p).is_file(),p
assert sha256(a.vocab_file)==c['input_hashes'][a.vocab_file]
write_json(R/'preflight.json',dict(status='PASS',seed=a.seed,initialization='scratch',parser='PASS',atomic_checkpoint_roundtrip='PASS',optimizer_next_update_roundtrip='PASS',initial_lr=initial_lr,full_input_hashes='verified by GPU launcher before training'))
print('PREFLIGHT_PASS',a.seed,flush=True)
