"""Score every natural candidate, preserving raw scores in the candidate-cache order."""
import gzip
import json
import zlib
from collections import Counter
import numpy as np
from gate import FORMAL, OUT, SIZES, TRAIN, read, save, require_frozen_selection
from train_four import Parallel, tf, ShardLoader, ordered_feeds, validation_groups
from charged import full_rank_data as data
from charged.full_rank_train import validation_counts

def run_split(name, graph, session, selection):
    cache = OUT/name
    dest = cache/'predictions'
    dest.mkdir(exist_ok=True)
    total = Counter()
    n = read(cache/'manifest.json')['splits']['val']['shards']
    provenance = {}
    if FORMAL:
        from hashlib import sha256
        training_cache = TRAIN/'cache'
        for filename, local_keys in [('manifest.json', {'splits'}), ('core.json', {'manifest_sha'}),
                                 ('search.json', {'manifest_sha','core_sha'})]:
            train_spec, test_spec = read(training_cache/filename), read(cache/filename)
            if {k:v for k,v in train_spec.items() if k not in local_keys} != {
                    k:v for k,v in test_spec.items() if k not in local_keys}:
                raise ValueError(f'Training and test settings differ in {filename}.')
        for filename, key, target in [('core.json','manifest_sha','manifest.json'),
                                  ('search.json','manifest_sha','manifest.json'),
                                  ('search.json','core_sha','core.json')]:
            if read(cache/filename)[key] != data.digest(cache/target):
                raise ValueError(f'Stale cache provenance in {cache/filename}.')
        provenance = dict(selection_sha256=sha256((OUT/'selection.json').read_bytes()).hexdigest(),
                          search_sha256=sha256((cache/'search.json').read_bytes()).hexdigest())
    for shard in range(n):
        stem = dest/f'{shard:05d}'
        marker = stem.with_suffix('.json')
        if marker.exists():
            prev=read(marker)
            if any(prev.get(k) != v for k,v in provenance.items()):
                raise ValueError(f'Stale prediction shard {marker}')
            assert prev['epoch']==selection['epoch'] and stem.with_suffix('.npz').exists() and stem.with_suffix('.jsonl.gz').exists()
            total.update(prev['counts'])
            continue
        counts=Counter()
        stored={}
        with data.open_shard(cache,'val',shard) as db, gzip.open(stem.with_suffix('.partial.gz'),'wt') as f:
            groups=validation_groups(data.shard_rows(db))
            loader=ShardLoader(cache,'val',shard,graph)
            for rows,feed in zip(groups,ordered_feeds(loader,groups,6,4,False)):
                scores=session.run(graph.scores,feed)
                assert len(scores)==rows[0]['count'] and np.isfinite(scores).all()
                q=rows[0]['query']
                r,blob=db.execute('select r,candidates from queries where q=?',(q,)).fetchone()
                pool=json.loads(zlib.decompress(blob))
                assert len(scores)==len(pool)
                top=np.argsort(-scores,kind='stable')[:10]
                print(json.dumps(dict(query=q, reactant=r, top10=[pool[int(j)][0] for j in top])),file=f)
                stored[str(q)]=scores
                counts.update(validation_counts(scores,rows))
        np.savez(stem.with_suffix('.partial.npz'),**stored)
        stem.with_suffix('.partial.npz').replace(stem.with_suffix('.npz'))
        stem.with_suffix('.partial.gz').replace(stem.with_suffix('.jsonl.gz'))
        save(marker,dict(epoch=selection['epoch'],counts=dict(counts),**provenance))
        total.update(counts)
    assert (total['rows'],total['queries'])==SIZES[name]
    return dict(counts=dict(total),query_hit1=total['query_top1']/total['queries'],
                row_hit1=total['top1']/total['rows'],conditional_ce=total['ce_sum']/total['covered'] if total['covered'] else None)

def main():
    selection=require_frozen_selection()
    tf.disable_v2_behavior()
    with tf.device('/gpu:0'):
        graph=Parallel(4)
    cfg=tf.ConfigProto(allow_soft_placement=True,intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)
    cfg.gpu_options.allow_growth=True
    with tf.Session(config=cfg) as sess:
        assert len([d for d in sess.list_devices() if d.device_type=='GPU'])==4
        graph.restore.restore(sess,selection['checkpoint'])
        sess.run(graph.sync)
        results={name:run_split(name,graph,sess,selection) for name in SIZES}
    save(OUT/'results.json',dict(selection=selection,splits=results))

if __name__=='__main__':
    main()
