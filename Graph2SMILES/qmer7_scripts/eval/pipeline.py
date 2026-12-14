import json,subprocess,sys,time,traceback,os
from pathlib import Path
R=Path(sys.argv[1]);sys.path.insert(0,str(R));from formal_common import write_json,sha256
def run(stage,script,directory):
 write_json(R/'pipeline_phase.json',dict(stage=stage,time=time.time()))
 with (R/(stage+'.log')).open('w') as f:
  p=subprocess.run([sys.executable,str(script),str(directory)],stdout=f,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError(stage+' failed; see stage log')
try:
 run('full_validation',R/'evaluate.py',R)
 best=json.loads((R/'best.json').read_text());assert json.loads((R/'COMPLETE.json').read_text())['full_evaluated']==160
 assert sha256(best['checkpoint'])==best['checkpoint_sha256']
 E=R/'evaluation';c=json.loads((E/'config.json').read_text());c.update(checkpoint=best['checkpoint'],checkpoint_sha256=best['checkpoint_sha256']);write_json(E/'config.json',c)
 write_json(R/'SELECTION_READY.json',dict(status='PASS',best=best))
 run('B128_inference',E/'gpu.py',E)
 write_json(R/'PIPELINE_GPU_COMPLETE.json',dict(status='PASS',best=best));write_json(R/'pipeline_phase.json',dict(stage='gpu_complete',time=time.time()))
except BaseException:
 write_json(R/'PIPELINE_FAILURE.json',dict(traceback=traceback.format_exc()));raise
