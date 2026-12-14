from common import *

def evaluate_loss(model,args,loader,beta,device='cuda:0',expected=NVAL):
 was=model.training;old_beta=args.beta;cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all() if device.startswith('cuda') else [];totals={k:0. for k in ['loss','pred_loss','bond_loss','charge_loss','aroma_loss','kl']};count=0
 try:
  model.eval();args.beta=beta
  with torch.no_grad():
   for index,(ids,features) in enumerate(loader):
    assert np.array_equal(ids.numpy(),np.arange(count,count+len(ids)))
    torch.manual_seed(830001+index)
    batch={k:v.to(device,non_blocking=True) for k,v in features.items()};out=model('train',batch)
    sums=torch.stack([out[k].double().sum() for k in totals]);assert torch.isfinite(sums).all().item()
    for k,value in zip(totals,sums.tolist()):totals[k]+=value
    count+=len(ids)
  assert count==expected
  return {'rows':count,'beta':beta,'mean':{k:v/count for k,v in totals.items()},'mc_draws_per_row':1,'seed_rule':'830001+batch_index, reset per checkpoint','dropout':False,'aggregation':'sum per-reaction loss / all validation rows'}
 finally:
  args.beta=old_beta;model.train(was);torch.set_rng_state(cpu_rng)
  if gpu_rng:torch.cuda.set_rng_state_all(gpu_rng)

def fixed_batch(batch):
    ids, raw = batch
    width = raw["element"].shape[1]
    assert width <= 23
    result = {}
    for k, v in raw.items():
        assert v.shape[1] == width
        out = v.new_full((len(ids), 23, *v.shape[2:]), 1)
        out[:, :width] = v
        result[k] = out.to("cuda")
    return ids, result

def main():
 assert json.loads((RUN_DIR/'TRAIN_COMPLETE.json').read_text())['completed'];configure()
 hashes={'train':sha(TRAIN/'MANIFEST.json'),'val':verify_cache(VAL,NVAL)}
 loader=DataLoader(Cached(VAL),batch_size=512,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn',worker_init_fn=worker_init,collate_fn=collate,generator=torch.Generator().manual_seed(777))
 batches=[fixed_batch(b) for b in loader]
 assert sum(len(ids) for ids,_ in batches)==NVAL
 model,opt,sched,args=model_optimizer();del opt,sched
 candidates=sorted((RUN_DIR/'checkpoints').glob('epoch_*.pt'));assert len(candidates)==CONFIG['epochs']
 if CONFIG['retain_all_recovery']:candidates+=sorted((RUN_DIR/'recovery').glob('step_*.pt'))
 (RUN_DIR/'validation_pad23').mkdir(exist_ok=True);ranking=[]
 for checkpoint in candidates:
  destination=RUN_DIR/'validation_pad23'/(checkpoint.parent.name+'_'+checkpoint.stem+'.json');digest=sha(checkpoint)
  if destination.exists():
   record=json.loads(destination.read_text());assert record['width']==23 and record['checkpoint_sha256']==digest and record['config']==CONFIG and record['cache_hashes']==hashes
  else:
   saved=torch.load(checkpoint,map_location='cpu',weights_only=False);check_saved(saved,hashes)
   model.load_state_dict(saved['model'],strict=True);train_beta=saved['beta'];step=saved['global_step'];ep=saved['epoch_index'];del saved
   beta=0.1 if CONFIG['val_beta_mode']=='fixed_0.1' else train_beta
   start=time.time();metric=evaluate_loss(model,args,batches,beta)
   assert metric["rows"]==NVAL and abs(metric["mean"]["loss"]-metric["mean"]["pred_loss"]-0.1*metric["mean"]["kl"])<1e-5
   record={'width':23,'checkpoint':str(checkpoint.relative_to(RUN_DIR)),'checkpoint_sha256':digest,'global_step':step,'completed_epochs':ep,'training_beta':train_beta,'metric':metric,'seconds':time.time()-start,'config':CONFIG,'cache_hashes':hashes}
   write(destination,record);print('VAL',record['checkpoint'],metric['mean'],flush=True)
  ranking.append({'checkpoint':record['checkpoint'],'checkpoint_sha256':digest,'global_step':record['global_step'],'val_loss':record['metric']['mean']['loss'],'beta':record['metric']['beta']})
  ranking.sort(key=lambda r:(r['val_loss'],r['global_step'],r['checkpoint']));write(RUN_DIR/'VALIDATION_RANKING.json',ranking)
 best=ranking[0];tmp=RUN_DIR/'best.pt.tmp'
 if tmp.is_symlink():tmp.unlink()
 tmp.symlink_to(best['checkpoint']);tmp.replace(RUN_DIR/'best.pt')
 write(RUN_DIR/'BEST.json',{'selected':best,'padding_width':23,'rule':'fixed width 23 minimum full-validation mean loss, tie earlier global step','validation_rows':NVAL,'candidate_count':len(ranking),'val_beta_mode':CONFIG['val_beta_mode'],'test_set_used':False})
 write(RUN_DIR/'COMPLETE.json',{'completed':True,'epochs':CONFIG['epochs'],'global_steps':CONFIG['total_steps'],'all_checkpoint_validation_complete':True,'candidate_count':len(ranking),'best':best,'test_set_used':False})
 print('FORMAL_TRAINING_AND_SELECTION_COMPLETE',best,flush=True)
if __name__=='__main__':main()
