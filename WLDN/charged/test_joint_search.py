"""Regression tests for reactant-only candidate search and the Coley ranker."""
import importlib.util
import unittest

import numpy as np
from rdkit import rdBase

from .edits import Edits, decode, identity
from .graph import RankDiff, features, pack_graphs
from .ranker import CandidatePool, rank_prediction
from .search import balanced_charge_hypotheses, connected_bond_groups


def independent_sites():
    return {
        "reactant": "[H:1][Cl:2].[H:3][F:4].[Na:5].[Li:6].[Br:7].[I:8]",
        "bonds": [(1, 2, 0., -.1), (3, 4, 0., -.2)],
        "charges": [(5, 1, .7), (6, 1, -.2), (7, -1, .3), (8, -1, -.4)],
    }


class JointSearchTests(unittest.TestCase):
    def test_bond_only_charge_only_and_multiple_charges_for_each_bond(self):
        pool = CandidatePool(independent_sites(), 128)
        candidates = {candidate.edits for candidate in pool.candidates}
        bond_sets = [(), ((1, 2, 0.),), ((3, 4, 0.),)]
        charge_sets = [(), ((5, 1), (7, -1)), ((6, 1), (8, -1))]
        for bonds in bond_sets:
            for charges in charge_sets:
                self.assertIn(Edits(bonds, charges), candidates)
        trials = {tuple(map(tuple, row["bonds"])): row for row in pool.native_stats["bond_charge_trials"]}
        self.assertEqual(set(trials), set(bond_sets))
        for row in trials.values():
            self.assertTrue(row["empty"])
            self.assertGreaterEqual(row["nonempty"], 2)
            self.assertEqual(row["assignments"], row["nonempty"] + 1)
        self.assertFalse(any(len(edit.bonds) == 2 for edit in candidates))

    def test_disconnected_direct_is_preserved(self):
        prediction = independent_sites()
        prediction["bonds"] = [(1, 2, 0., .1), (3, 4, 0., .2)]
        prediction["charges"] = []
        pool = CandidatePool(prediction, 64)
        expected = Edits(((1, 2, 0.), (3, 4, 0.)))
        self.assertEqual(pool.direct, expected)
        self.assertEqual(pool.candidates[0].edits, expected)
        self.assertEqual(pool.direct_key, identity("[H].[Cl].[H].[F].[Na].[Li].[Br].[I]"))

    def test_three_and_seven_site_alternatives_repair_invalid_direct(self):
        fixtures = [
            ("[Mg:1].[Cl:2].[F:3]", ((1, 2), (2, -1), (3, -1)), "[Mg+2].[Cl-].[F-]"),
            ("[Na:1].[Li:2].[K:3].[Cs:4].[F:5].[Cl:6].[O:7]",
             ((1, 1), (2, 1), (3, 1), (4, 1), (5, -1), (6, -1), (7, -2)),
             "[Na+].[Li+].[K+].[Cs+].[F-].[Cl-].[O-2]"),
        ]
        for reactant, actions, target in fixtures:
            with self.subTest(sites=len(actions)):
                logits = [(*action, 1. if action != actions[-1] else -.1) for action in actions]
                pool = CandidatePool(dict(reactant=reactant, bonds=[], charges=logits), 32)
                self.assertIsNone(pool.direct_key)
                self.assertIn("conservation", pool.direct_error)
                outputs = {c.edits: c.product for c in pool.candidates}
                self.assertEqual(outputs[Edits(charges=actions)], identity(target))
                self.assertTrue(all(sum(q for _, q in e.charges) == 0 for e in outputs))

    def test_three_bond_candidate_requires_joint_charge_before_sanitization(self):
        reactant = "[O:1]([H:2])[H:3].[C:4]([H:5])([H:6])([H:7])[Cl:8]"
        bonds = ((1, 4, 1.), (4, 7, 0.), (4, 8, 0.))
        charges = ((1, 1), (8, -1))
        with rdBase.BlockLogs(), self.assertRaisesRegex((ValueError, RuntimeError), "(?i)valence"):
            decode(reactant, Edits(bonds))
        prediction = dict(reactant=reactant, bonds=[(*b, -.1) for b in bonds],
                          charges=[(1, 1, 1.), (8, -1, -.1)])
        pool = CandidatePool(prediction, 128)
        self.assertFalse(pool.direct.bonds)
        candidate = {c.edits: c for c in pool.candidates}[Edits(bonds, charges)]
        self.assertEqual(candidate.product, identity("[Cl-].[H].[H][C]([H])[O+]([H])[H]"))
        with rdBase.BlockLogs():
            atoms, _, atom_nb, _, degree = pack_graphs([pool.reactant, candidate.mol])
        self.assertEqual(atoms.shape[:2], (2, 8))
        h_sites = [1, 2, 4, 5, 6]  # zero-based tensor positions
        np.testing.assert_equal(atoms[:, h_sites, features.elem_list.index("H")], 1.)
        charge_start = len(features.elem_list)
        charge = atoms[:, :, charge_start:charge_start + 7].argmax(axis=-1) - 3
        np.testing.assert_equal(charge[:, [0, 7]], [[0, 0], [1, -1]])

        def neighbors(graph, map_id):
            i = map_id - 1
            return sorted(1 + atom_nb[graph, i, :degree[graph, i], 1])

        self.assertEqual(neighbors(0, 4), [5, 6, 7, 8])
        self.assertEqual(neighbors(1, 4), [1, 5, 6])
        self.assertEqual(neighbors(1, 1), [2, 3, 4])
        self.assertEqual(neighbors(1, 7), [])
        self.assertEqual(neighbors(1, 8), [])

    def test_order_replacement_changes_bond_tensor_once_per_endpoint(self):
        prediction = dict(reactant="[C:1]=[N:2]", bonds=[(1, 2, 1., 1.)], charges=[])
        pool = CandidatePool(prediction, 32)
        candidate = {c.edits: c for c in pool.candidates}[Edits(((1, 2, 1.),))]
        with rdBase.BlockLogs():
            _, bonds, atom_nb, bond_nb, degree = pack_graphs([pool.reactant, candidate.mol])
        np.testing.assert_equal(degree, [[1, 1], [1, 1]])
        np.testing.assert_equal(atom_nb[:, :, 0, 1], [[1, 0], [1, 0]])
        np.testing.assert_equal(bond_nb[:, :, 0, 1], 0)
        np.testing.assert_equal(bonds[:, 0, :4], [[0, 1, 0, 0], [1, 0, 0, 0]])

    def test_caps_and_same_site_alternatives(self):
        qs = {(site, delta): 1. for site in range(1, 10) for delta in (-2, -1, 1, 2)}
        assignments = balanced_charge_hypotheses(qs)
        self.assertEqual(assignments[0], ())
        self.assertEqual(max(map(len, assignments)), 7)
        for assignment in assignments:
            self.assertEqual(sum(delta for _, delta in assignment), 0)
            self.assertEqual(len(assignment), len(dict(assignment)))
        # Sixteen adjacent proposals admit exactly one connected 16-bond set;
        # the 15-bond cap excludes it while retaining both contiguous 15-subsets.
        chain = [(i, i + 1, 1., 1.) for i in range(1, 17)]
        _, counts = connected_bond_groups(chain)
        self.assertEqual(max(counts), 15)
        self.assertEqual(counts[15], 2)
        alternatives = [(1, 2, 1., .9), (1, 2, 2., .8), (2, 3, 1., .7)]
        groups, counts = connected_bond_groups(alternatives)
        self.assertEqual(dict(counts), {1: 3, 2: 2})
        for group in groups:
            for _, bonds in group:
                self.assertEqual(len(bonds), len({(a, b) for a, b, _ in bonds}))


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is required for Rank-Diff scoring")
class JointScoreTests(unittest.TestCase):
    def test_real_rankdiff_score_decomposition(self):
        import tensorflow.compat.v1 as tf

        tf.disable_v2_behavior()
        config = tf.ConfigProto(device_count={"GPU": 0}, inter_op_parallelism_threads=1,
                                intra_op_parallelism_threads=1)
        prediction = independent_sites()
        with tf.Graph().as_default(), rdBase.BlockLogs():
            tf.set_random_seed(21)
            model = RankDiff(12, 1, .001)
            with tf.Session(config=config) as session:
                session.run(tf.global_variables_initializer())
                output = [rank_prediction(prediction, 128, 128, model, session, lambda_q=weight)
                          for weight in (1., .2)]
        by_product = [{row["product"]: row for row in result["candidates"]} for result in output]
        self.assertEqual(set(by_product[0]), set(by_product[1]))
        self.assertGreater(len(by_product[0]), 3)
        self.assertTrue(any(row["charge_logit_sum"] != 0. for row in by_product[0].values()))
        self.assertGreater(np.ptp([r["graph_score"] for r in by_product[0].values()]), 0.)
        for product, first in by_product[0].items():
            second = by_product[1][product]
            self.assertAlmostEqual(first["graph_score"], second["graph_score"], places=6)
            for row, weight in [(first, 1.), (second, .2)]:
                self.assertEqual(row["lambda_q"], weight)
                b = sum(v[-1] for v in prediction["bonds"] if list(v[:-1]) in row["bonds"])
                q = sum(v[-1] for v in prediction["charges"] if list(v[:-1]) in row["charges"])
                self.assertAlmostEqual(row["bond_logit_sum"], b)
                self.assertAlmostEqual(row["charge_logit_sum"], q)
                self.assertAlmostEqual(row["prior"], b + weight * q)
                self.assertAlmostEqual(row["score"], row["graph_score"] + b + weight * q, places=5)
            self.assertAlmostEqual(first["score"] - second["score"], .8 * first["charge_logit_sum"], places=5)


if __name__ == "__main__":
    unittest.main()
