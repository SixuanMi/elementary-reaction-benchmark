"""Regression checks for the history-best loss that was previously lost to FIFO."""
import json,math,tempfile
from pathlib import Path
import checkpoint_retention as cr
with tempfile.TemporaryDirectory() as folder:
    run=Path(folder);(run/'checkpoints').mkdir()
    def metrics(step,loss):return {'step':step,'cross_entropy':loss,'target_tokens':123}
    def validate(p,step):assert p.read_text()=='weights_'+str(step);return {'step':step,'passed':True}
    for step,loss in [(1,.5),(2,.3),(3,.4),(4,.3)]:
        pending=run/('pending_'+str(step));pending.write_text('weights_'+str(step))
        record,improved=cr.retain_checkpoint(pending,run/'checkpoints'/('model_'+str(step)+'.pt'),metrics(step,loss),123,validate,run)
        assert improved==(step in [1,2])
    assert len(list((run/'checkpoints').glob('*.pt')))==4
    assert json.loads((run/'best.json').read_text())['step']==2
    assert (run/'best.pt').read_text()=='weights_2'
    assert cr.digest(run/'best.pt')==json.loads((run/'best.json').read_text())['sha256']
    # A failed best-copy must preserve the previous best and the newly saved source.
    pending=run/'pending_5';pending.write_text('weights_5');original=cr.shutil.copyfile
    def fail_copy(*a,**kw):raise OSError('injected write failure')
    cr.shutil.copyfile=fail_copy
    try:
        try:cr.retain_checkpoint(pending,run/'checkpoints/model_5.pt',metrics(5,.2),123,validate,run);raise AssertionError('did not fail')
        except OSError:pass
    finally:cr.shutil.copyfile=original
    assert (run/'checkpoints/model_5.pt').read_text()=='weights_5'
    assert (run/'best.pt').read_text()=='weights_2'
    assert json.loads((run/'best.json').read_text())['step']==2
    for loss,tokens in [(float('nan'),123),(.1,122)]:
        pending=run/'bad';pending.write_text('weights_6');m=metrics(6,loss);m['target_tokens']=tokens
        try:cr.retain_checkpoint(pending,run/'bad_final.pt',m,123,validate,run);raise RuntimeError('invalid validation accepted')
        except AssertionError:pass
        assert not (run/'bad_final.pt').exists()
print('RETENTION_TEST_PASSED: improve/worsen/tie; all retained; failed copy preserves best/source; invalid validation rejected')
