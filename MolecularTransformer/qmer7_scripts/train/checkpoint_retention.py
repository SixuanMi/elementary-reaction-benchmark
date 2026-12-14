"""Atomic metadata and best-copy publication; native neural checkpoint format unchanged."""
import hashlib,json,math,os,shutil
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(str(tmp),str(path))

def retain_checkpoint(pending,final,metrics,expected_tokens,validate,run):
    pending=Path(pending);final=Path(final);run=Path(run)
    assert math.isfinite(metrics['cross_entropy'])
    assert metrics['target_tokens']==expected_tokens
    assert pending.stat().st_size>0 and not final.exists()
    checked=validate(pending,metrics['step'])
    with pending.open('rb') as f:os.fsync(f.fileno())
    sha=digest(pending);os.replace(str(pending),str(final))
    record=dict(metrics,checkpoint=str(final),sha256=sha,bytes=final.stat().st_size,validation=checked)
    atomic_json(final.with_suffix('.json'),record)
    best_path=run/'best.json'
    best=json.loads(best_path.read_text()) if best_path.exists() else None
    improved=best is None or metrics['cross_entropy']<best['cross_entropy']
    if improved:
        temp=run/'best.pt.tmp';shutil.copyfile(str(final),str(temp))
        with temp.open('rb') as f:os.fsync(f.fileno())
        assert digest(temp)==sha
        os.replace(str(temp),str(run/'best.pt'))
        record['best_checkpoint']=str(run/'best.pt')
        atomic_json(best_path,record)
    history_path=run/'checkpoint_index.json'
    history=json.loads(history_path.read_text()) if history_path.exists() else []
    history.append(record);atomic_json(history_path,history)
    # Never delete or rotate any checkpoint. Source files allow recovery even if
    # a machine fails between publishing best.pt and its verified metadata.
    return record,improved
