"""Measure archived Ranker weights and training-target priors for the protocol review."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from charged import full_rank_data as data


def prior_gaps(cache):
    result = {True: [], False: []}
    with data.open_shard(cache, 'train', 0) as db:
        priors = {}
        for row in data.shard_rows(db):
            q = row['query']
            if q not in priors:
                blobs = db.execute('select graphs from chunks where q=? order by block', (q,))
                priors[q] = np.concatenate([data.unpack_arrays(blob)[-1] for blob, in blobs])
            p = priors[q][data.row_graph_ids(row,None)[1:]]
            result[bool(row['injected'])].append(float(p.max()-p[row['target']]))
    return {('injected' if k else 'natural'): dict(count=len(v), median=float(np.median(v)),
                maximum=max(v), q95=float(np.percentile(v,95))) for k,v in result.items()}


def weights(prefix):
    reader = tf.train.load_checkpoint(str(prefix))
    result = {}
    for name in sorted(reader.get_variable_to_shape_map()):
        if '/Adam' in name or name.startswith('beta'):
            continue
        a = reader.get_tensor(name).astype(np.float64)
        result[name] = dict(maximum=float(np.abs(a).max()), l2=float(np.linalg.norm(a)))
    return dict(tensors=result, global_l2=float(np.linalg.norm([x['l2'] for x in result.values()])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    epochs = []
    for i in range(1,5):
        d = args.run/'ranker-4gpu/epochs'/f'{i:02d}'
        record = json.loads((d/'metrics.json').read_text())
        epochs.append(dict(epoch=i, metrics=record, weights=weights(d/'model')))
    result = dict(epochs=epochs, training_shard_zero_prior_gap=prior_gaps(args.run/'cache'))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
