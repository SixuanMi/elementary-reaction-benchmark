import json
from pathlib import Path

def bind(train, protocol):
    read = lambda path: json.loads(path.read_text())
    done = read(train/'COMPLETE.json')
    best = read(train/'BEST.json')
    cfg = read(train/'CONFIG.json')
    assert done['completed'] and done['all_checkpoint_validation_complete']
    assert best['candidate_count'] == done['epochs'] == cfg['epochs'] == 300
    assert best['validation_rows']==351080 and not best['test_set_used']
    ranking = read(train/'VALIDATION_RANKING.json')
    assert len(ranking) == len({r['checkpoint'] for r in ranking}) == 300
    selected = min(ranking,key=lambda r:(r['val_loss'], r['global_step']))
    assert selected == best['selected'] == done['best']
    path = train / selected['checkpoint']
    assert path.is_file() and path.samefile(train/'best.pt')
    epoch = int(path.stem.split('_')[-1])
    assert selected['global_step'] == epoch * cfg['steps_per_epoch']
    settings = dict(protocol, checkpoint=str(path), checkpoint_sha256=selected['checkpoint_sha256'],
                    checkpoint_epoch=epoch, training_seed=cfg['seed'])
    dest = train/'test'/'CONFIG.json'
    if dest.exists():
        assert read(dest) == settings
    else:
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(settings,indent=2))
        tmp.replace(dest)

if __name__ == '__main__':
    import sys
    root = Path(__file__).resolve().parent
    from compare_val import compare
    compare(root / sys.argv[1], json.loads((root/'test_protocol.json').read_text()))
