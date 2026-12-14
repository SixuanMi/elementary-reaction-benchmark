"""Regression for re-perception of a Kekulé prediction during scoring."""
import unittest

from charged.edits import Edits, decode, identity, parse
from charged.evaluate import checked_product, inventory


class ScoringTest(unittest.TestCase):
    def test_explicit_kekule_prediction_is_distinct_from_aromatic_gold(self):
        reactant = "[c:1]1([H:7])[c:2]([H:8])[c:3]([H:9])[c:4]([H:10])[c:5]([H:11])[c:6]1[H:12]"
        edits = Edits(((1, 2, 2), (2, 3, 1), (3, 4, 2), (4, 5, 1), (5, 6, 2), (1, 6, 1)))
        rmol = parse(reactant)
        aromatic = "[H][c]1[c]([H])[c]([H])[c]([H])[c]([H])[c]1[H]"
        kekule = "[H][C]1=[C]([H])[C]([H])=[C]([H])[C]([H])=[C]1[H]"
        self.assertEqual(identity(rmol), aromatic)
        self.assertEqual(identity(decode(rmol, edits)), kekule)
        self.assertEqual(identity(parse(kekule)), aromatic)
        candidate = dict(product=kekule, **edits.as_dict())
        self.assertEqual(checked_product(candidate, rmol, inventory(rmol), 1), kekule)


if __name__ == "__main__":
    unittest.main()
