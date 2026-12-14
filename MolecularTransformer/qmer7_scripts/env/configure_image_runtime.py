"""Install the verified cuBLAS runtime and reversible conda activation hooks."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path

ROOT=Path(os.environ.get('MT_ROOT', str(Path(__file__).resolve().parents[2])))
PREFIX=Path(os.environ.get('MT_ENV_PREFIX', sys.prefix))
SOURCE=ROOT/'inputs/cublas11.5.1.109'
DEST=PREFIX/'lib/cuda_compat'
assert (PREFIX/'bin/python').exists()
DEST.mkdir(exist_ok=True)
manifest=json.loads((SOURCE/'manifest.json').read_text())
for name,digest in manifest['sha256'].items():
    assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    shutil.copy2(SOURCE/name,DEST/name)
    assert hashlib.sha256((DEST/name).read_bytes()).hexdigest()==digest
    alias=DEST/(name.split('.so.')[0]+'.so.11')
    if alias.is_symlink():alias.unlink()
    alias.symlink_to(name)
if (SOURCE/'licenses').exists():shutil.copytree(SOURCE/'licenses',DEST/'licenses',dirs_exist_ok=True)
shutil.copy2(SOURCE/'manifest.json',DEST/'manifest.json')
variables={
    'LD_PRELOAD':str(DEST/'libcublasLt.so.11')+':'+str(DEST/'libcublas.so.11'),
    'LD_LIBRARY_PATH':str(DEST),
    'NVIDIA_TF32_OVERRIDE':'0',
    'CUDA_LAUNCH_BLOCKING':'1',
    'CUDA_CACHE_PATH':'/root/.cache/origin_mt_cuda',
    'CUDA_CACHE_MAXSIZE':'2147483648',
    'CUDA_FORCE_PTX_JIT':None,
    'CUDA_DISABLE_PTX_JIT':None,
}
activate=['# Generated for original MT; deactivate restores all previous values.']
deactivate=[]
for name,value in variables.items():
    prev='_ORIGIN_MT_PREV_'+name
    activate+=['if [ "${'+name+'+x}" = x ]; then', '  export '+prev+'="$'+name+'"', '  export '+prev+'_SET=1', 'else', '  unset '+prev, '  export '+prev+'_SET=0', 'fi']
    activate.append('unset '+name if value is None else 'export '+name+'="'+value+'"')
    deactivate+=['if [ "${'+prev+'_SET:-0}" = 1 ]; then', '  export '+name+'="${'+prev+'}"', 'else', '  unset '+name, 'fi', 'unset '+prev+' '+prev+'_SET']
for folder,lines in [('activate.d',activate),('deactivate.d',deactivate)]:
    p=PREFIX/'etc/conda'/folder;p.mkdir(parents=True,exist_ok=True)
    (p/'origin_mt_runtime.sh').write_text('\n'.join(lines)+'\n')
wrapper=['#!/usr/bin/env bash','set -euo pipefail']
for name,value in variables.items():wrapper.append('unset '+name if value is None else 'export '+name+'="'+value+'"')
wrapper+=['mkdir -p "$CUDA_CACHE_PATH"', 'export PYTHONDONTWRITEBYTECODE=1', 'export PYTHONPATH="'+str(ROOT/'repo')+'${PYTHONPATH:+:$PYTHONPATH}"', 'exec "'+str(PREFIX/'bin/python')+'" "$@"']
path=Path(os.environ.get('MT_WRAPPER_PATH', str(PREFIX/'bin/origin-mt-python')));path.write_text('\n'.join(wrapper)+'\n');path.chmod(0o755)
cache=Path(os.environ.get('CUDA_CACHE_PATH', str(Path.home()/'.cache/origin_mt_cuda')));cache.mkdir(parents=True,exist_ok=True)
subprocess.run(['tar','-xzf',str(ROOT/'runs/cublas_workbench_20261105_01/jit_cache.tar.gz'),'--strip-components=1','-C',str(cache)],check=True)
out=ROOT/'environment/port4444_20261106'
(out/'runtime_manifest.json').write_text(json.dumps({'prefix':str(PREFIX),'runtime':manifest,'variables':variables,'wrapper':str(path)},indent=2))
print('Runtime configured:',PREFIX)
