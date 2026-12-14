import hashlib
from common import *

def resume_probe(path,dataset,order,model,opt,sched,args,hashes):
 checkpoint=torch.load(path,map_location='cpu',weights_only=False);pos=checkpoint['position'];ids,b=collate([dataset[int(i)] for i in order[pos:pos+512]]);assert np.array_equal(ids.numpy(),order[pos:pos+512]);batch={k:v.to('cuda:0') for k,v in b.items()}
 def trial():
  restore(checkpoint,model,opt,sched,args,hashes);model.train();loss=train_step(model,opt,sched,args,batch,checkpoint['global_step'])
  weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};optim={k:{n:v.detach().cpu().clone() if torch.is_tensor(v) else v for n,v in values.items()} for k,values in opt.state_dict()['state'].items()}
  return loss,weights,optim,sched.state_dict(),args.beta,torch.get_rng_state().clone(),[x.clone() for x in torch.cuda.get_rng_state_all()]
 first=trial();second=trial()
 assert all(math.isclose(first[0][k],second[0][k],rel_tol=1e-5,abs_tol=1e-7) for k in first[0])
 assert all(torch.allclose(first[1][k],second[1][k],rtol=1e-5,atol=1e-7) for k in first[1])
 for k in first[2]:
  for field,x in first[2][k].items():
   y=second[2][k][field];assert torch.allclose(x,y,rtol=1e-5,atol=1e-7) if torch.is_tensor(x) else x==y
 assert first[3]==second[3] and first[4]==second[4] and torch.equal(first[5],second[5]) and all(torch.equal(x,y) for x,y in zip(first[6],second[6]))
 restore(checkpoint,model,opt,sched,args,hashes)
 write(RUN_DIR/'GPU_RESUME_VERIFIED.json',{'passed':True,'step':checkpoint['global_step'],'next_batch_equal':True,'optimizer_scheduler_beta_rng_verified':True,'rtol':1e-5,'atol':1e-7})

def main():
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 hashes={'train':verify_cache(TRAIN,NTRAIN),'val':verify_cache(VAL,NVAL)}
 if (RUN_DIR/'CONFIG.json').exists():assert json.loads((RUN_DIR/'CONFIG.json').read_text())==CONFIG
 else:write(RUN_DIR/'CONFIG.json',CONFIG)
 configure();dataset=Cached(TRAIN);model,opt,sched,args=model_optimizer();ep=0;position=0;step=0;loss_sum=0.
 previous=latest_checkpoint()
 if previous:
  checkpoint=torch.load(previous,map_location='cpu',weights_only=False);restore(checkpoint,model,opt,sched,args,hashes);ep=checkpoint['epoch_index'];position=checkpoint['position'];step=checkpoint['global_step'];loss_sum=checkpoint['epoch_loss_sum'];del checkpoint
  print('RESUMING',previous,ep,position,step,flush=True)
 assert step==ep*STEPS_EPOCH+math.ceil(position/CONFIG['batch'])
 attempt=str(time.time_ns());write(RUN_DIR/('RUN_'+attempt+'.json'),{'config':CONFIG,'cache_hashes':hashes,'resumed_from':str(previous) if previous else None,'starting_epoch':ep,'starting_step':step,'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'source_hashes':{f:sha(P/f) for f in ['model.py','layer.py','preprocess.py','utils.py','optimization.py']}})
 stop=threading.Event();monitor=threading.Thread(target=telemetry,args=(stop,),daemon=True);monitor.start()
 try:
  with (RUN_DIR/('training_'+attempt+'.jsonl')).open('w',buffering=1) as log:
   while ep<CONFIG['epochs']:
    started=time.time();order=np.random.RandomState(CONFIG['seed']+ep).permutation(NTRAIN);seen=np.zeros(NTRAIN,np.bool_);seen[order[:position]]=True
    loader=DataLoader(dataset,batch_size=CONFIG['batch'],sampler=Order(order,position),num_workers=2,pin_memory=True,persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn',worker_init_fn=worker_init,collate_fn=collate,generator=torch.Generator().manual_seed(CONFIG['seed']+7000+ep))
    model.train()
    for ids,b in loader:
     ix=ids.numpy();assert np.array_equal(ix,order[position:position+len(ix)]) and not seen[ix].any();seen[ix]=True
     batch={k:v.to('cuda:0',non_blocking=True) for k,v in b.items()};lr=opt.param_groups[0]['lr'];beta=args.beta;values=train_step(model,opt,sched,args,batch,step)
     position+=len(ix);step+=1;loss_sum+=values['loss']*len(ix)
     record={'epoch':ep+1,'global_step':step,'rows_in_epoch':position,'batch_actual':len(ix),'lr':lr,'lr_next':opt.param_groups[0]['lr'],'beta_used':beta,'beta_next':args.beta,**values};log.write(json.dumps(record)+'\n')
     if step%100==0:print('TRAIN',record,flush=True)
     if step%1000==0:
      path=RUN_DIR/'recovery'/f'step_{step:08d}.pt';save_checkpoint(path,state(model,opt,sched,args,ep,position,step,loss_sum,hashes))
      if not (RUN_DIR/'GPU_RESUME_VERIFIED.json').exists():resume_probe(path,dataset,order,model,opt,sched,args,hashes)
      if not CONFIG['retain_all_recovery']:
       files=sorted((RUN_DIR/'recovery').glob('step_*.pt'))
       for obsolete in files[:-2]:obsolete.unlink()
    assert position==NTRAIN and seen.all() and step==(ep+1)*STEPS_EPOCH
    (RUN_DIR/'epochs').mkdir(exist_ok=True);write(RUN_DIR/'epochs'/f'epoch_{ep+1:03d}.json',{'epoch':ep+1,'global_step':step,'rows':position,'all_rows_exactly_once':True,'mean_training_loss':loss_sum/NTRAIN,'attempt_seconds':time.time()-started,'order_sha256':hashlib.sha256(order.tobytes()).hexdigest(),'lr_next':opt.param_groups[0]['lr'],'beta':args.beta})
    ep+=1;position=0;loss_sum=0.;save_checkpoint(RUN_DIR/'checkpoints'/f'epoch_{ep:03d}.pt',state(model,opt,sched,args,ep,position,step,loss_sum,hashes))
    print('EPOCH_COMPLETE',ep,step,flush=True);del loader
  assert step==CONFIG['total_steps'] and ep==CONFIG['epochs']
  final=RUN_DIR/'final.pt';tmp=RUN_DIR/'final.pt.tmp'
  if tmp.is_symlink():tmp.unlink()
  tmp.symlink_to('checkpoints/epoch_300.pt');tmp.replace(final)
  write(RUN_DIR/'TRAIN_COMPLETE.json',{'completed':True,'epochs':ep,'global_steps':step,'epoch_checkpoints':ep,'final_lr':opt.param_groups[0]['lr'],'cache_hashes':hashes,'validation_selection_pending':True})
 finally:stop.set();monitor.join(timeout=8)
if __name__=='__main__':main()
