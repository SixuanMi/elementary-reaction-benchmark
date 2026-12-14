"""Measure sustained multi-GPU RankDiff training with real full-budget batches."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

from bench import Parallel, tf, np, batches, feed_groups, cache

WARM = 32
GROUPS = 4096


def jobs(cache_dir, group_count):
    order = []
    for i in range(64):
        with cache.open_shard(cache_dir, 'train', i) as db:
            groups = batches(cache.shard_rows(db), 4, 24000, np.random.SeedSequence([42,1,i]))
        order.extend((i, group) for group in groups)
        if len(order)>=WARM+group_count:
            return order[:WARM+group_count]
    raise RuntimeError('Insufficient ready shards')


class Loader:
    def __init__(self, root, graph):
        self.root = root
        self.graph = graph
        self.local = threading.local()

    def arrays(self, task):
        shard, group = task
        if getattr(self.local, 'shard', None) != shard:
            if hasattr(self.local,'db'):
                self.local.db.close()
            self.local.db = cache.connect_ro(cache.shard_path(self.root, 'train', shard))
            self.local.shard = shard
        return [cache.load_row_graphs(self.local.db,r) for r in group],group

    def tower_feed(self, tower, task):
        arrays, rows = self.arrays(task)
        return feed_groups(tower,arrays), rows

    def merge(self, parts):
        feed, labels, groups = {},[],[]
        count=0
        for partial,rows in parts:
            feed.update(partial)
            for row in rows:
                groups.extend([len(labels)]*row['count'])
                labels.append(count+row['target'])
                count+=row['count']
        feed.update({self.graph.order:np.arange(count,dtype=np.int32),
                     self.graph.groups:groups,self.graph.targets:labels})
        return feed

    def prepare(self, batch):
        if len(batch)==1:
            arrays, group = self.arrays(batch[0])
            return self.graph.feed(arrays, group)
        # Each tower scores a separate batch of whole reactions. The single global
        # softmax loss still normalizes per reaction and averages across all rows.
        return self.merge(self.tower_feed(tower,task) for tower,task in zip(self.graph.towers,batch))


def ordered_feeds(loader, work, ahead, workers, tower_threads):
    if not ahead:
        for task in work:
            yield loader.prepare(task)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(task):
            if tower_threads:
                return [pool.submit(loader.tower_feed,t,b) for t,b in zip(loader.graph.towers,task)]
            return pool.submit(loader.prepare,task)
        def receive(task):
            return loader.merge(f.result() for f in task) if tower_threads else task.result()
        futures=deque()
        iterator=iter(work)
        for task in iterator:
            futures.append(submit(task))
            if len(futures)==ahead:break
        for task in iterator:
            prepared=receive(futures.popleft())
            futures.append(submit(task))
            yield prepared
        while futures:
            yield receive(futures.popleft())


def measure_gpu(path, start, end, ngpu):
    series={i:[] for i in range(ngpu)}
    with path.open() as f:
        for row in csv.reader(f,skipinitialspace=True):
            if len(row)!=4:continue
            stamp=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
            if start<=stamp<end:
                series[int(row[1])].append((stamp,int(row[2]),int(row[3])))
    result={}
    for idx,data in series.items():
        assert data
        ts=np.array([d[0] for d in data]); util=np.array([d[1] for d in data])
        minute_means=[];minute_peaks=[]
        for minute in range(math.ceil(start/60),math.floor(end/60)):
            vals=util[(ts>=minute*60)&(ts<(minute+1)*60)]
            if not len(vals):raise ValueError('Missing a complete minute of GPU records')
            minute_means.append(float(vals.mean()));minute_peaks.append(int(vals.max()))
        high=np.r_[start,ts[util>60],end]
        max_low=float(np.diff(high).max())
        sample_gap=float(np.diff(np.r_[start,ts,end]).max())
        rolling=[];rolling_peaks=[]
        for i,t in enumerate(ts):
            if t+60>end:break
            window=util[i:np.searchsorted(ts,t+60)]
            rolling.append(float(window.mean()))
            rolling_peaks.append(int(window.max()))
        result[idx]=dict(samples=len(data),mean=float(util.mean()),peak=int(util.max()),
                         memory_max_mib=max(d[2] for d in data),calendar_means=minute_means,
                         calendar_peaks=minute_peaks,minimum_observed_rolling_mean=min(rolling) if rolling else None,
                         minimum_observed_rolling_peak=min(rolling_peaks,default=None),
                         maximum_gap_between_highs_s=max_low,maximum_sample_gap_s=sample_gap,
                         rolling_peak_over_60=(end-start>=60 and sample_gap<3 and max_low<60))
    return result


def arrange(order, mode):
    if mode!='balanced_reactions':
        return order
    def cost(entry):
        return sum((r['count']+1)*r['atoms'] for r in entry[1])
    # Neighboring towers receive similar amounts of graph work; all input rows
    # retain their own complete softmax. Keep warm-up separate from measurement.
    return order[:WARM]+[x for i in range(WARM,len(order),128)
                         for x in sorted(order[i:i+128],key=cost)]


def main(prod, out, ngpu=2):
    assert ngpu in (2,4,8)
    job_start=time.time()
    order=jobs(prod/'cache',GROUPS if ngpu==2 else 2*GROUPS)
    tf.set_random_seed(42)
    with tf.device('/gpu:0'):
        graph=Parallel(ngpu)
    loader=Loader(prod/'cache',graph)
    cfg=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2,allow_soft_placement=True)
    cfg.gpu_options.allow_growth=True
    cfg.gpu_options.visible_device_list=','.join(map(str,range(ngpu)))
    results=[]
    reference=None
    with tf.Session(config=cfg) as sess:
        assert sum(d.device_type=='GPU' for d in sess.list_devices())==ngpu
        sess.run(tf.global_variables_initializer())
        arms=[('serial',1,0,0),('prefetch',1,6,4)]
        if ngpu==2:
            arms.append(('whole_reactions',ngpu,6,4))
        else:
            arms.extend([('scaled_prefetch',1,6*ngpu,4*ngpu),
                         ('whole_reactions',ngpu,6,4*ngpu),
                         ('balanced_reactions',ngpu,6,4*ngpu)])
        for mode,step_width,ahead,workers in arms:
            graph.restore.restore(sess,str(out/'input/model'));sess.run(graph.sync)
            sequence=arrange(order,mode)
            work=[sequence[i:i+step_width] for i in range(0,len(order),step_width)]
            total_loss=0.;input_wait=0.;gpu_step=0.
            for phase,groups in [('warm',work[:WARM//step_width]),('timed',work[WARM//step_width:])]:
                start=time.time()
                cpu_start=time.process_time()
                mark=time.perf_counter()
                for i,feed in enumerate(ordered_feeds(loader,groups,ahead,workers,ngpu>2 and step_width>1)):
                    ready=time.perf_counter()
                    if phase=='warm' and i==0:
                        source_rows=[r for _,group in groups[0] for r in group]
                        if step_width>1:
                            # Independent reference for the merged optimizer step's loss.
                            controls=[]
                            for part in groups[0]:
                                old=loader.prepare([part])
                                controls.append((len(part[1]),float(sess.run(graph.loss,old))))
                            ref=sum(k*v for k,v in controls)/len(source_rows)
                        else:ref=None
                        md=tf.RunMetadata()
                        _,loss,norm=sess.run([graph.step,graph.loss,graph.norm],feed,options=tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE),run_metadata=md)
                        trace={d.device:sum('MatMul' in n.node_name and 'grad' in n.node_name.lower() for n in d.node_stats) for d in md.step_stats.dev_stats}
                        assert all(trace.get(f'/device:GPU:{idx}/stream:all',0)>0 for idx in range(ngpu))
                        probe=dict(loss=float(loss),norm=float(norm),gradient_matmuls=[trace[f'/device:GPU:{j}/stream:all'] for j in range(ngpu)])
                        if ref is not None:
                            probe['independent_ce_abs']=float(abs(ref-loss));assert np.isclose(loss,ref,atol=1e-4,rtol=1e-5)
                        elif reference is None:reference=float(loss)
                        else:assert np.isclose(loss,reference,atol=1e-5)
                    else:
                        _,loss,norm=sess.run([graph.step,graph.loss,graph.norm],feed)
                    if not np.isfinite([loss,norm]).all():raise ValueError('Nonfinite update')
                    if phase=='timed':
                        total_loss+=float(loss)*len(feed[graph.targets])
                        input_wait+=ready-mark
                        gpu_step+=time.perf_counter()-ready
                    mark=time.perf_counter()
                    if i and i%512==0:print(mode,phase,i,'/',len(groups),flush=True)
                end=time.time()
                cpu_seconds=time.process_time()-cpu_start
            ids=[r for _, group in sequence[WARM:] for r in group]
            seconds=end-start
            record=dict(mode=mode,start=start,end=end,seconds=seconds,updates=len(work)-WARM//step_width,
                        rows=len(ids),candidates=sum(r['count'] for r in ids),row_order=hashlib.sha256(json.dumps([r['row'] for r in ids]).encode()).hexdigest(),
                        rows_s=len(ids)/seconds,mean_loss=total_loss/len(ids),input_wait_s=input_wait,session_step_s=gpu_step,probe=probe,
                        gpu_count=ngpu,cpu_workers=workers,prefetch_batches=ahead,
                        cpu_seconds=cpu_seconds,row_multiset=hashlib.sha256(json.dumps(sorted(r['row'] for r in ids)).encode()).hexdigest(),
                        devices=measure_gpu(out/'gpu.csv',start,end,ngpu))
            results.append(record)
            (out/(mode+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            print('RESULT',mode,round(record['rows_s'],3),[round(d['mean'],2) for d in record['devices'].values()],flush=True)
    assert len({r['row_multiset'] for r in results})==1 and len({r['row_order'] for r in results if r['mode']!='balanced_reactions'})==1
    data=dict(arms=results,whole_run=measure_gpu(out/'gpu.csv',job_start,time.time(),ngpu),
              snapshot=json.loads((out/'input/snapshot.json').read_text()))
    (out/'result.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 2)
