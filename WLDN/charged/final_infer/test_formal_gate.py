"""The test evaluator may only open a validation-selected, completed formal run."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from charged.final_infer import gate
from charged import formal_core


class TestFormalGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.rank = self.run/'ranker'
        for path in [self.run/'core', self.run/'cache', self.rank]:
            path.mkdir()
        def mock(patcher):
            patcher.start()
            self.addCleanup(patcher.stop)
        core = dict(epoch=23, step=504712, prefix='model-504712')
        mock(patch.multiple(gate, FORMAL=True, TRAIN=self.run, RANK=self.rank))
        mock(patch.object(formal_core, 'verify_selection', return_value=core))
        mock(patch.object(formal_core, 'verify_training_cache', return_value=core))
        self.write(self.run/'core/selection.json', core)
        self.settings = dict(seed=42, protocol='full_validation_core_batch4_stepdecay_v2', epochs=3,
                             learning_rate_decay_factor=.9, learning_rate_decay_steps=35000, effective_batch=4,
                             core_epoch=23, core_step=504712)
        for key,name in [('cache_manifest_sha256','manifest'),('search_sha256','search')]:
            p = self.run/'cache'/f'{name}.json'
            self.write(p, {'file':name})
            self.settings[key] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.write(self.rank/'settings.json', self.settings)
        self.epochs = []
        for i,(hits, ce) in enumerate([(499, 2.),(500, 4.),(500, 4.)], 1):
            folder = self.rank/'epochs'/f'{i:02d}'
            folder.mkdir(parents=True)
            r = dict(epoch=i, checkpoint=f'epochs/{i:02d}/model', updates=702195*i,
                     validation=dict(rows=351080,queries=74041,covered=900,query_covered=800,
                                     query_top1=hits,conditional_ce=ce),
                     train=dict(rows=2808778,updates=702195))
            self.epochs.append(r)
            for suffix in ['index','data-00000-of-00001']:
                (folder/f'model.{suffix}').write_bytes(b'fixture')
        self.publish()

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data))

    def publish(self):
        for r in self.epochs:
            self.write(self.rank/Path(r['checkpoint']).parent/'metrics.json', r)
        self.write(self.rank/'state.json', dict(complete=True, history=self.epochs, best=self.epochs[1]))
        self.write(self.rank/'best.json', self.epochs[1])

    def test_tiebreaks_and_prerequisite(self):
        self.assertEqual(gate.select()['epoch'], 2)
        self.write(self.rank/'state.json', {'complete':False})
        self.assertIsNone(gate.select())

    def test_partial_validation_rejected(self):
        self.epochs[0]['validation']['rows'] -= 1
        self.publish()
        with self.assertRaises(ValueError):
            gate.select()

    def test_old_optimization_and_stale_cache_rejected(self):
        self.write(self.rank/'settings.json', dict(self.settings, effective_batch=1))
        with self.assertRaises(ValueError):
            gate.select()
        self.write(self.rank/'settings.json', dict(self.settings, learning_rate_decay_steps=25000))
        with self.assertRaises(ValueError):
            gate.select()
        self.write(self.rank/'settings.json', self.settings)
        self.write(self.run/'cache/search.json', {'file':'another core'})
        with self.assertRaises(ValueError):
            gate.select()

    def test_conflicting_checkpoint_or_update_count_rejected(self):
        self.write(self.rank/'best.json', self.epochs[0])
        with self.assertRaises(ValueError):
            gate.select()
        self.epochs[1]['train']['updates'] += 1
        self.publish()
        with self.assertRaises(ValueError):
            gate.select()


if __name__ == '__main__':
    unittest.main()
