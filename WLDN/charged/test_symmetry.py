"""Symmetry, paired edit transport, and production Core tensor regressions."""
from itertools import combinations
import unittest

import numpy as np
from rdkit import rdBase

from .core import packed_inputs, prepare, targets, training_edits
from .edits import Edits, decode, identity
from .symmetry import FEATURE_DIM, canonical_edits, describe
from .symmetry_metamorphic import coordinates, make_variant, map_edits

DIMER = "[O:11][O:17].[O:31][O:37]"


class SymmetryTests(unittest.TestCase):
    def test_explicit_hydrogens_share_orbit_and_train_on_one_edit(self):
        r = "[H:31][C:3]([H:9])([H:15])[H:21]"
        hydrogens = {31, 9, 15, 21}
        layout = describe(r)
        self.assertIn(hydrogens, [set(group) for group in layout.groups])
        labels = [Edits(((3, h, 0),)) for h in hydrogens]
        reps = {canonical_edits(r, label) for label in labels}
        self.assertEqual(len(reps), 1)
        self.assertEqual(len({layout.features[h] for h in hydrogens}), 4)
        reference = next(iter(reps))
        self.assertEqual(canonical_edits(r, reference), reference)
        for label in labels:
            self.assertEqual(identity(decode(r, reference)), identity(decode(r, label)))
        self.assertEqual(canonical_edits(r, Edits()), Edits())

    def test_heavy_atom_orbits_and_distinct_atom_attributes(self):
        for r, same in (
            ("[Cl:1][C:2]([Cl:7])=[O:3]", True),
            ("[37Cl:1][C:2]([Cl:7])=[O:3]", False),
            ("[O-:1].[O:7]", False),
            ("[CH3:1].[CH4:7]", False),
            ("[Cl:1].[Br:7]", False),
        ):
            with self.subTest(r=r):
                self.assertEqual(any({1,7} <= set(g) for g in describe(r).groups), same)
        r = "[Cl:1][C:2]([Cl:7])=[O:3]"
        self.assertEqual(canonical_edits(r, Edits(((1,2,0),))), canonical_edits(r, Edits(((2,7,0),))))

    def test_joint_edits_preserve_relative_component_and_product(self):
        left = Edits(((11,17,0),), ((11,1),(17,-1)))
        swapped = Edits(((31,37,0),), ((37,1),(31,-1)))
        remote_charge = Edits(((11,17,0),), ((31,1),(37,-1)))
        self.assertEqual({*describe(DIMER).groups[0]}, {11,17,31,37})
        reps = [canonical_edits(DIMER, x) for x in (left, swapped, remote_charge)]
        self.assertEqual(reps[0], reps[1])
        self.assertNotEqual(reps[0], reps[2])
        identities = [identity(decode(DIMER, e)) for e in (left, swapped, remote_charge)]
        self.assertEqual(identities[0], identities[1])
        self.assertNotEqual(identities[0], identities[2])
        self.assertEqual(identities, [identity(decode(DIMER, rep)) for rep in reps])

    def test_canonical_labels_survive_map_renaming_and_changed_traversal(self):
        raw = Edits(((11,17,0),), ((31,1),(37,-1)))
        expected = map_edits(canonical_edits(DIMER, raw), coordinates(DIMER))
        for seed in range(8):
            s, ren, reordered = make_variant(DIMER, seed)
            self.assertTrue(reordered)
            self.assertFalse(set(ren).intersection(ren.values()))
            label = canonical_edits(s, map_edits(raw, ren))
            self.assertEqual(map_edits(label, coordinates(s)), expected)
            self.assertEqual(identity(decode(s, label)), identity(decode(DIMER, raw)))

    def test_many_identical_fragments_and_explicit_atoms(self):
        # Ten interchangeable homonuclear pairs have 10! * 2**10 symmetries.
        r = ".".join(f"[H:{2*i+1}][H:{2*i+2}]" for i in range(10))
        self.assertEqual(len(describe(r).groups), 1)
        self.assertEqual(set(describe(r).groups[0]), set(range(1, 21)))
        self.assertEqual(canonical_edits(r, Edits(((1,2,0),), ((1,1),(2,-1)))),
                         canonical_edits(r, Edits(((19,20,0),), ((20,1),(19,-1)))))

    def test_real_core_target_features_in_canonical_coordinates(self):
        alt, ren, _ = make_variant(DIMER, 17)
        records = [prepare(r, symmetry="canonical") for r in (DIMER, alt)]
        gold = Edits(((11,17,0),), ((11,1),(17,-1)))
        raw = [gold, map_edits(gold, ren)]
        canon = [training_edits(r, e) for r, e in zip(records, raw)]
        blabels, qlabels = targets(records, canon)
        with rdBase.BlockLogs():
            nodes, _, _, _, _, _, pairs = packed_inputs(records)
        self.assertEqual(nodes.shape[-1], 91 + FEATURE_DIM)
        self.assertEqual(pairs.shape[-1], 10 + 2*FEATURE_DIM)
        by_pos = [[rec.ids.index(m) for m in describe(rec.reactant).order] for rec in records]

        for row, rec in enumerate(records):
            site = np.array(rec.symmetry_features, dtype=np.float32)
            np.testing.assert_array_equal(nodes[row, :len(rec.ids), -FEATURE_DIM:], site)
            for i, j in combinations(range(len(rec.ids)), 2):
                low, high = sorted((i,j), key=lambda k: site[k,0])
                expected = np.concatenate((site[low], site[high]))
                np.testing.assert_array_equal(pairs[row,i,j,10:], expected)
                np.testing.assert_array_equal(pairs[row,j,i,10:], expected)

        for arr in (pairs, blabels):
            np.testing.assert_array_equal(arr[0][np.ix_(by_pos[0], by_pos[0])],
                                          arr[1][np.ix_(by_pos[1], by_pos[1])])
        for arr in (nodes, qlabels):
            np.testing.assert_array_equal(arr[0, by_pos[0]], arr[1, by_pos[1]])
        self.assertEqual(training_edits(prepare(DIMER, symmetry="none"), gold), gold)


if __name__ == "__main__":
    unittest.main()
