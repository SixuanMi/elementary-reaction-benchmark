"""Export isolated R queries, or score full frozen targets offline."""
import argparse
import collections
import json
import os
from pathlib import Path

os.environ.setdefault('PROJECT_ROOT', str(Path(__file__).resolve().parent))
from qmer_prepare import rows, write
from src.qmer.scoring import score_query


def export(args):
    seen = set()
    with open(args.out, 'x') as f:
        for row in rows(args.source, args.split):
            qid = row['R_node_number']
            if qid not in seen:
                seen.add(qid)
                f.write(json.dumps({'query_id': qid, 'R_smiles': row['R_smiles']}) + '\n')
    print(json.dumps({'queries': len(seen), 'split': args.split}))


def score(args):
    predictions = {}
    with open(args.predictions) as f:
        for line in f:
            r = json.loads(line)
            if r['query_id'] in predictions:
                raise ValueError('duplicate_query_prediction')
            predictions[r['query_id']] = r
    truth = {}
    for row in rows(args.source, args.split):
        qid = row['R_node_number']
        if qid not in truth:
            truth[qid] = [row['R_smiles'], []]
        truth[qid][1].append(row['P_smiles'])
    if set(predictions) - set(truth):
        raise ValueError('unexpected_query_predictions')
    sums, statuses = collections.Counter(), collections.Counter()
    with open(args.out + '.per_query.jsonl', 'x') as details:
        for qid, (r, labels) in truth.items():
            pred = predictions.get(qid, {'status': 'missing_prediction', 'candidates': []})
            statuses[pred['status']] += 1
            result = score_query(r, labels, pred['candidates'], args.k)
            for key, val in result.items():
                if isinstance(val, (int, float)):
                    sums[key] += val
            result['query_id'] = qid
            details.write(json.dumps(result) + '\n')
    n = len(truth)
    write(args.out, {'split': args.split, 'K': args.k, 'queries': n,
        'MacroRecall': sums['recall'] / n, 'Hit': sums['hit'] / n,
        'MicroRecall_unique_labels': sums['hits'] / sums['n_labels'],
        'RowRecall': sums['row_hits'] / sums['row_labels'], 'Fill': sums['fill'] / n,
        'RawValidRate': sums['valid_candidates'] / sums['raw_candidates'] if sums['raw_candidates'] else 0.0,
        'RawConservedRate': sums['conserved_candidates'] / sums['raw_candidates'] if sums['raw_candidates'] else 0.0,
        'counts': sums, 'query_status': statuses,
        'candidate_protocol': 'native beam order; valid whole-system identity; first occurrence unique; no replenishment; no conservation filtering'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['export', 'score'])
    p.add_argument('--source', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--predictions')
    p.add_argument('--k', type=int, default=10)
    args = p.parse_args()
    if args.k < 1 or (args.stage == 'score' and not args.predictions):
        p.error('positive K and predictions for scoring are required')
    {'export': export, 'score': score}[args.stage](args)
