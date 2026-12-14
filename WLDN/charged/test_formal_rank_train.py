"""Regression for reaction-weighted updates, tile denominators, LR decay and exact resume."""
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

import numpy as np
import tensorflow.compat.v1 as tf
from .formal_rank_train import FormalRun, Parallel, reaction, record_validation, step_rate, physical_batches, tower_batch
from .test_full_rank_train import sample


def config():
    return tf.ConfigProto(device_count={"GPU":0},allow_soft_placement=True,
                          intra_op_parallelism_threads=2,inter_op_parallelism_threads=2)


def capture(path):
    r=tf.train.load_checkpoint(str(path))
    return {k:r.get_tensor(k) for k in r.get_variable_to_shape_map()}


class Fixture:
    """Two tiny train shards crossing an optimizer boundary, plus one missing natural target."""
    def __init__(self):
        self.arrays=[sample(k) for k in range(6)]
        self.rows=[dict(row=i+1,atoms=3,count=6,target=i,query=i,injected=False) for i in range(6)]

    @staticmethod
    def shard_path(cache,split,shard): return cache/split/f"part-{shard:05d}.sqlite"
    @staticmethod
    def connect_ro(path): return path
    def open_shard(self,cache,split,shard): return nullcontext(self.shard_path(cache,split,shard))
    def shard_rows(self,path):
        if path.parent.name=='val':
            return [self.rows[0],dict(self.rows[-1],target=None)]
        return list(self.rows[:3] if path.name=='part-00000.sqlite' else self.rows[3:])
    def load_row_graphs(self,conn,row): return self.arrays[row['query']]


class FormalTests(unittest.TestCase):
    def test_step_rate_schedule(self):
        self.assertAlmostEqual(step_rate(0), .001)
        self.assertAlmostEqual(step_rate(34999), .001)
        self.assertAlmostEqual(step_rate(35000), .0009)
        self.assertAlmostEqual(step_rate(2106584), .001 * .9**60)

    def test_validation_extrema_survive_checkpoint(self):
        agg=Counter()
        record_validation(agg,np.array([-250.,100.]),[dict(target=0,injected=False)])
        replay=Counter(json.loads(json.dumps(agg)))
        record_validation(replay,np.array([50.,-320.]),[dict(target=None,injected=False)])
        record_validation(replay,np.array([0.,6.]),[dict(target=1,injected=False)])
        self.assertEqual(replay['max_logit_spread'],370.)
        self.assertEqual(replay['max_conditional_row_ce'],350.)
        self.assertEqual(replay['covered'],2)

    def compare_pooled(self, ngpu, atom_limit, fused=False):
        fixture=Fixture(); arrays=fixture.arrays[:4]; rows=fixture.rows[:4]
        with TemporaryDirectory() as t:
            with tf.Graph().as_default():
                tf.set_random_seed(42)
                reference=Parallel(1)
                with tf.Session(config=config()) as sess:
                    sess.run(tf.global_variables_initializer())
                    reference.restore.save(sess,t+'/init',write_meta_graph=False)
                    loss,_=sess.run([reference.loss,reference.step],reference.feed(arrays,rows))
                    reference.restore.save(sess,t+'/reference',write_meta_graph=False)
            with tf.Graph().as_default():
                model=Parallel(ngpu,accumulate_rows=True)
                with tf.Session(config=config()) as sess:
                    sess.run(tf.global_variables_initializer()); model.restore.restore(sess,t+'/init')
                    sess.run(model.sync)
                    if fused:
                        _,value=sess.run((model.add_row,model.loss),tower_batch(model,arrays,rows))
                        values=[value]
                    else:
                        values=[reaction(model,sess,a,r,atom_limit,True) for a,r in zip(arrays,rows)]
                    sess.run(model.step,{model.divisor:1 if fused else 4,model.learning_rate:step_rate(0)})
                    model.restore.save(sess,t+'/actual',write_meta_graph=False)
            np.testing.assert_allclose(np.mean(values),loss,atol=2e-5)
            before,actual,expected=[capture(t+'/'+k) for k in ('init','actual','reference')]
            self.assertEqual(set(actual),set(expected)); self.assertEqual(len(actual),41)
            for k in expected:
                if '/Adam' in k or k.startswith('beta'):
                    np.testing.assert_allclose(actual[k],expected[k],rtol=4e-4,atol=2e-6,err_msg=k)
            self.assertTrue(any(np.any(actual[k]!=before[k]) for k in actual if '/Adam' in k))

    def test_single_dense_and_four_tiled(self):
        self.compare_pooled(1,24000)
        self.compare_pooled(4,6)

    def test_four_reaction_towers(self):
        self.compare_pooled(4,24000,True)
        rows=Fixture().rows*2
        groups=list(physical_batches(rows,2,24000))
        self.assertEqual([len(g) for g in groups],[1,1,4,4,1,1])
        self.assertEqual([x for g in groups for x in g],rows)
        self.assertTrue(all(len(g)==1 for g in physical_batches(rows,0,1)))

    def test_epoch_tail_and_resume(self):
        with TemporaryDirectory() as t:
            root=Path(t); api=Fixture();cache=root/'cache'
            for split,n in [('train',2),('val',1)]:
                (cache/split).mkdir(parents=True)
                for i in range(n):api.shard_path(cache,split,i).touch()
            (cache/'manifest.json').write_text(json.dumps(dict(per_size=100,budget=1500,attempt_limit=18000,
                lambda_q=1.,splits={'train':dict(rows=6,shards=2),'val':dict(rows=2,shards=1)})))
            (cache/'search.json').write_text('{}')
            args=SimpleNamespace(cache=cache,seed=42,epochs=2,decay_steps=2,batch=4,atom_limit=24000,allow_cpu=True,gpus=1,
                                 checkpoint_seconds=120.,checkpoint_updates=128,wait_seconds=1.,max_seconds=0.)
            for name,limits in [('whole',[0]),('resume',[1,0])]:
                args.out=root/name;args.out.mkdir()
                for limit in limits:
                    args.max_updates=limit
                    with tf.Graph().as_default():
                        rn=FormalRun(args,api,{'epoch':23,'step':504712})
                        rn.train()
                    state=json.loads((args.out/'state.json').read_text())
                    if limit:
                        self.assertEqual((state['updates'],state['totals']['rows'],state['shard_position'],state['batch_position']),
                                         (1,4,1,1))
                self.assertEqual(state['updates'],4)
                for epoch,h in enumerate(state['history'],1):
                    self.assertEqual((h['train']['rows'],h['train']['updates'],h['validation']['rows']),(6,2,2))
                    self.assertAlmostEqual(h['train']['learning_rate'],step_rate(h['updates']-1,2))
            a,b=[capture(root/n/'epochs/02/model') for n in ('whole','resume')]
            for k in a: np.testing.assert_array_equal(a[k],b[k],err_msg=k)
            last=root/'resume/settings.json'
            old=json.loads(last.read_text());old.pop('protocol');last.write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError,'different cache or training configuration'):
                FormalRun(args,api,{'epoch':23,'step':504712})


if __name__=='__main__':
    unittest.main()
