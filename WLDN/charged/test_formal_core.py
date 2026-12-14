"""Validation-only selection rejects truncated history, altered weights and mismatched caches."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .formal_core import SPLITS, best_epoch, select, verify_selection, verify_training_cache


def write(path, doc):
    path.write_text(json.dumps(doc))


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sources = {k:dict(rows=v[0],sha256=v[1]) for k,v in SPLITS.items()}
        self.manifest = self.root/'manifest.json'
        write(self.manifest,dict(sources=self.sources))
        self.history = []
        for i in range(1,51):
            loss = 2. if i in (11,23) else 3.
            self.history.append(dict(epoch=i, end_step=i*21944, train_rows=2808778, val_rows=351080,
                                     val_loss=loss, val_bce=dict(bond=loss-1,charge=1.)))
        self.report = dict(settings=dict(selection="minimum full validation bond+charge BCE", model=dict(seed=137),
                                         max_epochs=50, batch=128, manifest_sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest()),
                           completed_epochs=50,history=self.history,best_epoch=11,best_val_loss=2.,best_checkpoint="model-241384")
        self.src=self.root/'training'
        self.out=self.root/'out'/'core'
        best=self.src/'best'
        best.mkdir(parents=True)
        write(self.src/'training.json',self.report)
        write(best/'config.json',dict(seed=137))
        (best/'checkpoint').write_text('model_checkpoint_path: "model-241384"\n')
        for ext in ('.index','.data-00000-of-00001'):
            (best/('model-241384'+ext)).write_bytes(b'fixture')

    def test_tie_and_hash(self):
        lock=select(self.src,self.manifest,137,self.out)
        self.assertEqual(lock['epoch'],11)
        self.assertEqual(verify_selection(self.out,137),lock)
        with self.assertRaises(ValueError):
            verify_selection(self.out,42)
        (self.out/'model-241384.index').write_bytes(b'different')
        with self.assertRaises(ValueError):
            verify_selection(self.out,137)

    def test_partial_validation(self):
        self.history[14]['val_rows']-=1
        with self.assertRaises(ValueError):
            best_epoch(self.report,137)

    def test_old_cache(self):
        select(self.src,self.manifest,137,self.out)
        cache=self.out.parent/'cache'
        cache.mkdir()
        write(cache/'manifest.json',dict(seed=137,splits={k:dict(v,seed=137) for k,v in self.sources.items()}))
        write(cache/'core.json',dict(config=dict(seed=137),checkpoint={'old-model.index':'abc'}))
        write(cache/'search.json',{})
        with self.assertRaisesRegex(ValueError,'not bound'):
            verify_training_cache(cache,137)
