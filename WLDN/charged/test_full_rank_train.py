"""Verify complete-pool chunked gradients, native restore, and interrupted shard traversal."""
import contextlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import tensorflow.compat.v1 as tf

from .full_rank_train import TrainingGraph, Run, feed_groups, validation_counts
from .graph import RankDiff, features
from .medium_rank import tf_config


def sample(seed):
    rng = np.random.default_rng(seed)
    g,n = 7,3
    at = rng.random((g,n,features.atom_fdim),dtype=np.float32)
    bo = rng.random((g,n,features.bond_fdim),dtype=np.float32)
    nb = np.zeros((g,n,features.max_nb), np.int32)
    nb[:,:,0] = np.array([1,2,0])
    degree = np.ones((g,n), np.int32)
    return at,bo,nb,nb,degree,rng.normal(size=g-1).astype(np.float32)


class Fixtures:
    def __init__(self):
        self.data = [sample(12),sample(7)]
        self.rows = [
            dict(query=q,row=q+1,count=6,atoms=3,target=i,injected=False)
            for q,i in enumerate([4,2])
        ]

    def open_shard(self, cache,split,shard):
        return contextlib.nullcontext(split)

    def shard_rows(self,split):
        return self.rows if split=="train" else [self.rows[0],dict(self.rows[1],target=None)]

    def load_row_graphs(self,conn,row):
        return self.data[row["query"]]


class FullRankTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.disable_v2_behavior()

    def test_chunked_update_and_native_checkpoint(self):
        api = Fixtures()
        arrays,row=api.data[0],api.rows[0]
        with TemporaryDirectory() as out, tf.Graph().as_default():
            tf.set_random_seed(42)
            graph=TrainingGraph(tf)
            with tf.Session(config=tf_config(tf)) as session:
                session.run([tf.global_variables_initializer(),tf.local_variables_initializer()])
                init=graph.saver.save(session,out+"/initial",write_meta_graph=False)
                dense=graph.train_batch(session,[arrays],[row],100)
                final=graph.saver.save(session,out+"/dense",write_meta_graph=False)
                scores=session.run(graph.model.score,feed_groups(graph.model,[arrays]))
                session.run(tf.local_variables_initializer())
                graph.saver.restore(session,init)
                tiny=graph.train_batch(session,[arrays],[row],9)
                chunk_scores=session.run(graph.model.score,feed_groups(graph.model,[arrays]))
                np.testing.assert_allclose(tiny[:2],dense[:2],rtol=2e-4,atol=1e-5)
                np.testing.assert_allclose(chunk_scores,scores,rtol=2e-4,atol=1e-4)
                chunked=graph.saver.save(session,out+"/chunked",write_meta_graph=False)
                x, y = tf.train.load_checkpoint(final),tf.train.load_checkpoint(chunked)
                self.assertEqual(set(x.get_variable_to_shape_map()),set(y.get_variable_to_shape_map()))
                # Compare all first- and second-moment arrays. This catches
                # independent per-chunk normalization and per-chunk stepping.
                for name in x.get_variable_to_shape_map():
                    if "Adam" in name or name.startswith("beta"):
                        np.testing.assert_allclose(x.get_tensor(name),y.get_tensor(name),rtol=2e-4,atol=1e-6)
            with tf.Graph().as_default(), tf.Session(config=tf_config(tf)) as sess:
                native=RankDiff(500,3,.001)
                native.saver.restore(sess,chunked)
                feed=feed_groups(graph.model,[arrays])
                native_feed={dst:feed[src] for dst,src in zip(native.inputs,native_inputs(graph))}
                native_feed[native.prior]=arrays[-1]
                reread=sess.run(native.score,native_feed)
                np.testing.assert_allclose(reread,chunk_scores,rtol=2e-4,atol=1e-4)

    def test_checkpoint_cursor_and_validation(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cache=root/"cache"
            for split in ("train","val"):
                (cache/split).mkdir(parents=True)
                (cache/split/"part-00000.sqlite").touch()
            (cache/"manifest.json").write_text(json.dumps(dict(
                per_size=100,budget=1500,attempt_limit=18000,lambda_q=1.,
                splits={s:dict(rows=2,queries=2,shards=1) for s in ("train","val")})))
            (cache/"search.json").write_text("{}")
            args=SimpleNamespace(cache=cache,seed=42,batch=1,atom_limit=100,epochs=1,
                                 max_seconds=0,wait_seconds=0,checkpoint_updates=16,checkpoint_seconds=60,
                                 allow_cpu=True)
            for folder in ("resumed","single"):
                args.out=root/folder
                args.out.mkdir()
                cuts = (1,0) if folder=="resumed" else (0,)
                for limit in cuts:
                    args.max_updates=limit
                    with tf.Graph().as_default():
                        Run(args,Fixtures()).train()
                    state=json.loads((args.out/"state.json").read_text())
                    if limit:
                        self.assertEqual(state["updates"],1)
                        self.assertEqual(state["batch_position"],1)
                        self.assertFalse(state["complete"])
                self.assertTrue(state["complete"])
                self.assertEqual(state["updates"],2)
                self.assertEqual(state["best"]["validation"]["covered"],1)
                self.assertEqual(state["best"]["validation"]["rows"],2)
            left,right=[tf.train.load_checkpoint(str(root/s/"epochs/01/model")) for s in ("single","resumed")]
            for key in left.get_variable_to_shape_map():
                np.testing.assert_allclose(left.get_tensor(key),right.get_tensor(key),rtol=1e-6,atol=1e-7)

    def test_absent_validation_product(self):
        out=validation_counts(np.array([0.3]),[{"target":None,"injected":False}])
        self.assertEqual(out["query_top128"],0)
        self.assertEqual(out["covered"],0)


def native_inputs(graph):
    return graph.model.inputs


if __name__=="__main__":
    unittest.main()
