import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from training_support import atomic_json

R=Path(__file__).resolve().parent
processes={};logs={};last_plot=None
def state(phase,**kw):
    value=dict(phase=phase,unix=time.time(),**kw);atomic_json(R/'progress.json',value);print(json.dumps(value),flush=True)
def plot():
    global last_plot
    with open(R/'plot_generation.log','a') as out:
        result=subprocess.run([sys.executable,str(R/'plot_progress.py'),str(R)],stdout=out,stderr=subprocess.STDOUT)
    atomic_json(R/'last_plot_status.json',dict(returncode=result.returncode,unix=time.time()))
    last_plot=time.time()
def failures():
    return {str(seed):p.returncode for seed,p in processes.items() if p.poll() is not None and p.returncode!=0}
try:
    (R/'launch_once.lock').mkdir(exist_ok=False)
    assert json.loads((R/'preflight_acceptance.json').read_text())['passed']
    for n,h in json.loads((R/'wrapper_sha256.json').read_text()).items():
        assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
    for seed in [2025,2026,2027]:
        state('loading_seed',seed=seed)
        logs[seed]=open(R/f'seed_{seed}_console.log','a',buffering=1)
        cmd=[sys.executable,str(R/'train_worker.py'),'--seed',str(seed),'--output',str(R/f'seed_{seed}'),
             '--config',str(R/'configs/formal.gin'),'--barrier']
        processes[seed]=subprocess.Popen(cmd,stdout=logs[seed],stderr=subprocess.STDOUT)
        deadline=time.time()+1200
        while not (R/f'seed_{seed}/cache_ready.json').exists():
            if failures():raise RuntimeError('Worker failed before start: '+json.dumps(failures()))
            if time.time()>deadline:raise TimeoutError(f'Cache loading seed{seed}')
            time.sleep(2)
    atomic_json(R/'start_training.json',dict(unix=time.time(),seeds=[2025,2026,2027],from_scratch=True))
    state('training',pids={str(s):p.pid for s,p in processes.items()})
    # A server-side artifact cadence survives a disconnected desktop/SSH tunnel.
    plot()
    while any(p.poll() is None for p in processes.values()):
        failed=failures()
        atomic_json(R/'worker_status.json',dict(unix=time.time(),exit_codes={str(s):p.poll() for s,p in processes.items()}))
        if failed:state('training_with_failed_seed',failures=failed)
        if time.time()-last_plot>=86400:plot()
        time.sleep(30)
    plot()
    failed=failures()
    state('failed' if failed else 'completed',exit_codes={str(s):p.returncode for s,p in processes.items()})
    atomic_json(R/'completion.json',dict(unix=time.time(),success=not failed,exit_codes={str(s):p.returncode for s,p in processes.items()}))
    if failed:sys.exit(1)
finally:
    # Never automatically restart or overwrite any seed. Stop only on supervisor termination.
    for p in processes.values():
        if p.poll() is None:p.terminate()
    for p in processes.values():
        try:p.wait(timeout=20)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    for out in logs.values():out.close()
