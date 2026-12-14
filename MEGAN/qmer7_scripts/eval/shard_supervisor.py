"""Serial seeds with independent single-query native beam workers on one GPU."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from evaluate import write,sha
from throughput_probe import Monitor

E=Path(__file__).resolve().parent

def spawn(seed,mode,folder,index=0,workers=1):
    (folder/'logs').mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,LOGS_DIR=str(folder/'logs'),RANDOM_SEED=str(seed))
    if mode=='score':env['CUDA_VISIBLE_DEVICES']=''
    f=open(folder/'console.log','x')
    cmd=[sys.executable,str(E/'shard_worker.py'),'--seed',str(seed),'--mode',mode,
         '--worker-dir',str(folder),'--index',str(index),'--workers',str(workers)]
    return subprocess.Popen(cmd,env=env,cwd=str(folder),stdout=f,stderr=subprocess.STDOUT),f

def check(jobs):
    codes=[p.poll() for p,f in jobs]
    if any(c not in (None,0) for c in codes):
        for p,f in jobs:
            if p.poll() is None:p.terminate()
        for p,f in jobs:p.wait();f.close()
        raise RuntimeError('Worker failure: '+repr(codes))
    return codes

def wait(jobs,condition):
    while not condition():check(jobs);time.sleep(.5)
    check(jobs)

def join(jobs):
    wait(jobs,lambda:all(p.poll() is not None for p,f in jobs))
    for p,f in jobs:f.close()

def main():
    (E/'launch_once.lock').mkdir()
    assert sha(E/'manifest.json')==json.loads((E/'frozen_manifest_sha256.json').read_text())['sha256']
    for name,digest in json.loads((E/'wrapper_sha256.json').read_text()).items():assert sha(E/name)==digest,('wrapper_changed',name)
    manifest=json.loads((E/'manifest.json').read_text())
    for name,digest in json.loads((E/'code_sha256.json').read_text()).items():assert sha(E/'code'/name)==digest,('code_changed',name)
    for name,meta in manifest['datasets'].items():assert sha(E/'inputs'/name/'targets.jsonl.gz')==meta['targets_sha256']
    started=time.time();results=[]
    for n in [3,6,9]:
        base=E/'performance'/f'workers_{n}'
        folders=[base/f'worker_{i}' for i in range(n)]
        jobs=[spawn(2025,'probe',d,i,n) for i,d in enumerate(folders)]
        write(E/'job_progress.json',dict(phase='query_worker_throughput_probe',workers=n,unix=time.time()))
        wait(jobs,lambda:all((d/'ready.json').exists() for d in folders))
        with Monitor() as monitor:
            write(base/'go.json',dict(unix=time.time()))
            datasets={}
            for name in ['id_test','ood_size','ood_element']:
                wait(jobs,lambda:all((d/(name+'_ready.json')).exists() for d in folders))
                begin=time.time();write(base/(name+'_go.json'),dict(unix=begin))
                wait(jobs,lambda:all((d/(name+'_done.json')).exists() for d in folders))
                records=[json.loads((d/(name+'_done.json')).read_text()) for d in folders]
                end=max(x['end_unix'] for x in records);q=sum(x['queries'] for x in records)
                samples=[s for s in monitor.samples if begin<=s[0]<=end]
                datasets[name]=dict(queries=q,seconds=end-begin,queries_per_second=q/(end-begin),
                    mean_gpu_util=sum(s[1] for s in samples)/len(samples) if samples else None,
                    max_gpu_memory_mib=max(s[2] for s in samples) if samples else None,
                    completed_paths=sum(x['completed_paths'] for x in records))
                assert q==64 and datasets[name]['completed_paths']>0
            join(jobs)
        projected=sum(manifest['datasets'][name]['queries']/v['queries_per_second'] for name,v in datasets.items())*3
        item=dict(workers=n,datasets=datasets,projected_three_seed_hours=projected/3600)
        results.append(item);write(E/'worker_throughput.json',dict(configurations=results,complete=False))
    best=min(results,key=lambda x:x['projected_three_seed_hours'])
    n=best['workers'];hours=best['projected_three_seed_hours']
    plan=dict(mode='serial_seeds_parallel_query_shards',workers_per_seed=n,seeds=[2025,2026,2027],
        query_batch_size=1,path_batch_size=32,beam_size=128,max_steps=24,top_k_max=50,
        projected_inference_hours=hours,planning_range_hours=[hours*.8,hours*1.5],
        note='192 R-only timing queries on seed2025; no target accuracy used; range allows sample/seed variation and final scoring',
        selected_by='minimum projected three-seed inference duration among 3/6/9 query workers',
        checkpoint_selection='minimum validation loss')
    write(E/'worker_throughput.json',dict(configurations=results,best=best,complete=True))
    write(E/'dispatch_plan.json',plan);write(E/'pilot_eta.json',dict(plan=plan,unix=time.time()))
    scoring=[]
    for seed in [2025,2026,2027]:
        write(E/'job_progress.json',dict(phase='full_inference',seed=seed,query_workers=n,unix=time.time()))
        jobs=[spawn(seed,'full',E/f'seed_{seed}'/'workers'/f'worker_{i}',i,n) for i in range(n)]
        join(jobs)
        write(E/f'seed_{seed}'/'inference_complete.json',dict(success=True,workers=n,unix=time.time()))
        if scoring:join(scoring)
        scoring=[spawn(seed,'score',E/f'seed_{seed}'/'scoring')]
    write(E/'job_progress.json',dict(phase='final_scoring',unix=time.time()))
    join(scoring)
    summary={str(s):{name:json.loads((E/f'seed_{s}'/(name+'_metrics.json')).read_text()) for name in manifest['datasets']} for s in [2025,2026,2027]}
    write(E/'metrics_all_seeds.json',summary)
    write(E/'completion.json',dict(success=True,elapsed_seconds=time.time()-started,unix=time.time(),plan=plan))
    write(E/'job_progress.json',dict(phase='completed',unix=time.time()))

if __name__=='__main__':main()
