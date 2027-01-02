"""Audit published predictions and check that altered records are rejected."""
from copy import deepcopy
import unittest

import numpy as np

from reflection import summarize as audit


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.predictions = audit.read_bundle(audit.HERE)

    def test_replay(self):
        hits = audit.verify(self.records, self.predictions)
        for name, expected in audit.tables(self.records, hits, self.predictions).items():
            self.assertEqual((audit.HERE / name).read_text(encoding="utf8"), expected)

    def test_labels_and_offsets(self):
        rows = list(audit.error_rows(self.predictions))
        self.assertEqual(len(rows), 37)
        for row in rows[1:]:
            method, seed, point, distinct, correct, one, ahead, behind, other, repeated, rep_ok, first, five = row
            self.assertEqual(distinct + repeated, 2000)
            self.assertEqual(correct + one + ahead + behind + other, 10*distinct)
            pred = self.predictions[f"{method}_{seed}_{point}"]
            truth = audit.generate(seed)[1]
            self.assertEqual(correct + rep_ok, np.count_nonzero(pred == truth))
            # Independently count one-place skips with a slice, without argmax.
            mask = [len(set(row)) == 10 for row in truth]
            self.assertEqual(one, np.count_nonzero(pred[mask, :-1] == truth[mask, 1:]))
            mapping = (pred[mask, :, None] == truth[mask, None, :]).sum(0)
            self.assertEqual(five, mapping.diagonal(5).sum())
            self.assertEqual(first, mapping.diagonal()[:5].sum())
            self.assertLessEqual(five, ahead)

    def test_reject_wrong_epoch_or_unpaired_training(self):
        for field, value, error in [("chosen_epoch", 0, "first validation maximum"),
                                    ("init_sha", "0"*64, "initialization"),
                                    ("rng_sha", "0"*64, "RNG"),
                                    ("splits", [], "split mismatch")]:
            with self.subTest(field=field):
                bad = deepcopy(self.records)
                bad[-1][field] = value
                with self.assertRaisesRegex(ValueError, error):
                    audit.verify(bad, self.predictions)

    def test_reject_wrong_prediction(self):
        pred = dict(self.predictions)
        changed = pred["oriented_42_best"] = pred["oriented_42_best"].copy()
        answer = audit.generate(42)[1][0, 0]
        changed[0, 0] = 0 if changed[0, 0] == answer else answer
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            audit.verify(self.records, pred)

    def test_reject_missing_run(self):
        with self.assertRaisesRegex(ValueError, "run grid"):
            audit.verify(self.records[:-1], self.predictions)


if __name__ == "__main__":
    unittest.main()
