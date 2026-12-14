"""Compare candidate-parallel and original RankDiff updates on identical cached rows."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import tensorflow.compat.v1 as tf
from charged import full_rank_data as cache
from charged.full_rank_train import TrainingGraph, feed_groups, slice_graphs
from charged.medium_rank_graph import BatchedRankDiff, batches

tf.disable_v2_behavior()


GPUS={'one':1,'two':2,'four':4,'eight':8}


class Parallel:
    def __init__(self, ngpu, accumulate_rows=False):
        self.towers, weights = [], []
        for i in range(ngpu):
            scope = f'replica{i}'
            with tf.device(f'/gpu:{i}'), tf.variable_scope(scope):
                self.towers.append(BatchedRankDiff(tf, 500, 3, .001))
            weights.append({v.op.name[len(scope)+1:]: v for v in
                            tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope+'/')})
        left = weights[0]
        assert len(left) == 13 and all(w.keys()==left.keys() for w in weights)
        self.weights = left
        with tf.device('/gpu:0'):
            self.order = tf.placeholder(tf.int32, [None])
            self.groups = tf.placeholder(tf.int32, [None])
            self.targets = tf.placeholder(tf.int32, [None])
            combined = tf.concat([t.score for t in self.towers], axis=0)
            self.scores = tf.gather(combined, self.order)
            shifted = self.scores - tf.gather(tf.stop_gradient(tf.segment_max(self.scores,self.groups)),self.groups)
            self.loss = tf.reduce_mean(tf.log(tf.segment_sum(tf.exp(shifted),self.groups))
                                       - tf.gather(shifted,self.targets))
        # One full-pool loss per original row and one Adam update per production batch.
        params = [w[k] for w in weights for k in left]
        if accumulate_rows:
            # For oversized pools the caller supplies the derivative computed
            # with the full candidate denominator, then streams score tiles.
            derivative, = tf.gradients(self.loss, self.scores)
            self.score_derivative = tf.placeholder_with_default(derivative, [None])
            grads = tf.gradients(self.scores, params, grad_ys=self.score_derivative,
                                 colocate_gradients_with_ops=True)
        else:
            grads = tf.gradients(self.loss, params, colocate_gradients_with_ops=True)
        with tf.device('/gpu:0'):
            merged = [tf.add_n([tf.convert_to_tensor(g) for g in grads[i::len(left)]]) for i in range(len(left))]
            lr = .001
            if accumulate_rows:
                self.learning_rate = tf.placeholder(tf.float32, [])
                lr = self.learning_rate
                self.divisor = tf.placeholder(tf.float32, [])
                sums = [tf.Variable(tf.zeros_like(v.initial_value), trainable=False,
                                    name='row_sum_'+str(i)) for i,v in enumerate(left.values())]
                self.add_row = tf.group(*(a.assign_add(g) for a,g in zip(sums,merged)))
                merged = [a/self.divisor for a in sums]
            clipped, self.norm = tf.clip_by_global_norm(merged,50.)
            opt = tf.train.AdamOptimizer(lr, name='paired_adam')
            with tf.control_dependencies([tf.check_numerics(self.norm, 'Nonfinite gradient norm')]):
                update = opt.apply_gradients(zip(clipped,left.values()))
            mapping = dict(left)
            for k,v in left.items():
                mapping[k+'/Adam']=opt.get_slot(v,'m')
                mapping[k+'/Adam_1']=opt.get_slot(v,'v')
            for key in ('beta1_power','beta2_power'):
                mapping[key], = [v for v in opt.variables() if v.op.name.split('/')[-1].startswith(key)]
            self.restore = tf.train.Saver(mapping, max_to_keep=0)
        self.sync = tf.group(*(w[k].assign(v.read_value()) for w in weights[1:] for k,v in left.items()))
        with tf.control_dependencies([update]):
            after_update = [w[k].assign(v.read_value()) for w in weights[1:] for k,v in left.items()]
            if accumulate_rows:
                after_update.extend(a.assign(tf.zeros_like(a)) for a in sums)
            self.step = tf.group(*after_update)

    def feed(self, arrays, rows):
        sides = [[] for _ in self.towers]
        position = [[] for _ in self.towers]
        groups, targets = [], []
        start = 0
        for i,(a,row) in enumerate(zip(arrays,rows)):
            n = len(a[-1])
            width,extra=divmod(n,len(sides))
            lo=0
            for gpu,side in enumerate(sides):
                hi=lo+width+int(gpu<extra)
                side.append(slice_graphs(a,min(lo,n-1),hi))
                # A spare tower's dummy score is excluded from the global loss.
                position[gpu].extend(range(start+lo,start+hi) if lo<hi else [-1])
                lo=hi
            targets.append(start+row['target'])
            groups.extend([i]*n)
            start+=n
        pos = np.concatenate(position)
        valid = np.flatnonzero(pos>=0)
        order = valid[np.argsort(pos[valid])]
        data = {self.order:order,self.groups:groups,self.targets:targets}
        for t,parts in zip(self.towers,sides):
            data.update(feed_groups(t,parts))
        return data


def run(args, mode, block, shard):
    tf.reset_default_graph()
    tf.set_random_seed(42)
    config=tf.ConfigProto(allow_soft_placement=True,intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)
    config.gpu_options.allow_growth=True
    ngpu=GPUS[mode]
    config.gpu_options.visible_device_list=','.join(map(str,range(ngpu)))
    with tf.device('/gpu:0'):
        graph = TrainingGraph(tf) if mode=='one' else Parallel(ngpu)
    with tf.Session(config=config) as sess, cache.open_shard(args.prod/'cache','train',shard) as db:
        devices = [d.name for d in sess.list_devices() if d.device_type=='GPU']
        assert len(devices)==ngpu,devices
        sess.run([tf.global_variables_initializer(),tf.local_variables_initializer()])
        if mode=='one':
            graph.saver.restore(sess,str(args.out/'input/model'))
            weights={v.op.name:v for v in tf.trainable_variables()}
        else:
            graph.restore.restore(sess,str(args.out/'input/model'))
            sess.run(graph.sync)
            weights=graph.weights
        all_batches=batches(cache.shard_rows(db),4,24000,np.random.SeedSequence([42,1,shard]))
        warm=16
        groups=all_batches[:warm+args.steps]
        assert len(groups)==warm+args.steps
        nrows=ncand=0
        times=[]
        for i,rows in enumerate(groups):
            if i==warm:
                start=time.time()
            before=time.monotonic()
            arrays=[cache.load_row_graphs(db,r) for r in rows]
            if mode=='one':
                loss,norm,_=graph.train_batch(sess,arrays,rows,24000)
            else:
                feed=graph.feed(arrays,rows)
                if i==0:
                    # Place one unmeasured update under tracing to confirm real training kernels on both GPUs.
                    md=tf.RunMetadata()
                    loss,norm,_=sess.run((graph.loss,graph.norm,graph.step),feed,options=tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE),run_metadata=md)
                    trace={d.device:sum('MatMul' in n.node_name and ('grad' in n.node_name.lower()) for n in d.node_stats)
                           for d in md.step_stats.dev_stats}
                    (args.out/f'trace-{block}.json').write_text(json.dumps(trace,indent=2))
                else:
                    loss,norm,_=sess.run((graph.loss,graph.norm,graph.step),feed)
            if not np.isfinite([loss,norm]).all():raise ValueError('Nonfinite optimizer update')
            if i==0:
                np.savez(args.out/f'probe-{block}-{mode}.npz',loss=loss,norm=norm,**sess.run(weights))
            if i>=warm:
                times.append(time.monotonic()-before)
                nrows+=len(rows)
                ncand+=sum(r['count'] for r in rows)
        end=time.time()
        batch_ids=[[r['row'] for r in group] for group in groups]
        result=dict(mode=mode,block=block,shard=shard,updates=args.steps,rows=nrows,candidates=ncand,
                    start=start,end=end,seconds=end-start,rows_s=nrows/(end-start),
                    p50_step_ms=1000*np.median(times),p90_step_ms=1000*np.percentile(times,90),
                    order_hash=hashlib.sha256(json.dumps(batch_ids).encode()).hexdigest())
        (args.out/f'{block}-{mode}.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('prod',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('mode',choices=GPUS)
    parser.add_argument('block',type=int)
    parser.add_argument('--steps',type=int,default=192)
    args=parser.parse_args()
    run(args,args.mode,args.block,[0,17,38,66][args.block])
