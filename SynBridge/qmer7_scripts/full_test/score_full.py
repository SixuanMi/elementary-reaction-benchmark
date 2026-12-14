import sys
from collections import Counter
from protocol import BASE, SEED, RUN, OLD, SPLITS, KS, COUNTS, CHUNK, read, save, export, inputs, file, dump, load

prepare = '--prepare' in sys.argv
all_metrics = {}
for split in SPLITS:
    rows = inputs(split)
    gold = {r['R_id']:set(r['products']) for r in export(split,'gold')}
    assert set(gold)=={r['R_id'] for r in rows} and all(gold.values())
    assert sum(map(len,gold.values())) == COUNTS[split][1]
    if prepare:
        data = {r['R_id']:[] for r in rows[:100]}
        for rank in range(8):
            shard = read(RUN/f'first100.{split}.{rank}.json')
            assert shard.keys()==data.keys()
            for rid,v in shard.items():
                assert len(v)==16
                data[rid].extend(v)
        dump(file(split,0),data)
    hit = Counter()
    recall = Counter()
    valid = n = labels = 0
    for start in [0, *range(100,len(rows),CHUNK)]:
        if prepare and start:
            break
        data = load(file(split,start))
        expected = rows[start:start+(CHUNK if start else 100)]
        assert data.keys()=={r['R_id'] for r in expected}
        for rid,v in data.items():
            assert len(v)==128
            c = Counter(p for p in v if p is not None)
            valid += sum(c.values())
            ranked = [p for p,_ in c.most_common()]
            n += 1
            labels += len(gold[rid])
            for k in KS:
                h = len(gold[rid].intersection(ranked[:k]))
                hit[k] += int(h>0)
                recall[k] += h/len(gold[rid])
    metrics = {str(k):{'Hit':hit[k]/n,'Recall':recall[k]/n} for k in KS}
    all_metrics[split] = dict(queries=n,labels=labels,draws=n*128,valid=valid,metrics=metrics)
    if prepare:
        assert n == 100
    else:
        assert (n,labels)==COUNTS[split]
save(RUN/('pilot_audit.json' if prepare else 'metrics.json'),all_metrics)
if not prepare:
    lines=[f"# SynBridge σ=1.0 seed {SEED} 第 {read(RUN/'selection.json')['best_epoch']} 轮全量测试", '', '每 R 128 次原生正向采样，每次 100 步。有效产物按频次排序，同频按首次出现顺序，每个 R 等权。', '']
    for name in ('Hit','Recall'):
        lines += [f'## {name}（%）','','|测试集|查询数|有效率|'+ '|'.join(f'@{k}' for k in KS)+'|','|---|'+'---:|'*(2+len(KS))]
        for split,d in all_metrics.items():
            vals=[d['valid']/d['draws'],*(d['metrics'][str(k)][name] for k in KS)]
            lines += [f"|{split}|{d['queries']}|"+'|'.join(f'{100*v:.2f}' for v in vals)+'|']
        lines += ['']
    (RUN/'report.md').write_text('\n'.join(lines)+'\n')

    reference = read(BASE/'eval_s10_ck83_full128/metrics.json')
    delta = {}
    for split in reference:
        base = reference[split]
        new = all_metrics[split]
        assert all(base[k] == new[k] for k in ('queries','labels','draws'))
        delta[split] = {k:{m:100*(v-base['metrics'][k][m]) for m,v in pair.items()}
                        for k,pair in new['metrics'].items()}
    save(RUN/'minus_seed42_pp.json',delta)
