"""用模拟数据检查模型规则，同时核对随包提供的知识标签和缓存。"""
import unittest

import numpy as np
from scipy import sparse

from common.data import partitions, signatures
from common.io import cache_file
from common.metrics import evaluate, top_k
from models import v4, v10, v11


class VersionFour(unittest.TestCase):
    def test_partitions_are_disjoint(self):
        y = sparse.csr_matrix(np.repeat(np.eye(24), 2, axis=0))
        parts = list(partitions(y))
        audit = set(parts[-1][2])
        for name, train, val in parts:
            self.assertFalse(set(signatures(y[train])) & set(signatures(y[val])))
            if name != "audit":
                self.assertFalse(audit.intersection(train))
                self.assertFalse(audit.intersection(val))
        self.assertEqual(sorted(np.concatenate([v for _, _, v in parts])), list(range(48)))

    def test_grouped_targets_preserve_weighted_counts(self):
        x = sparse.csr_matrix([[1, 0], [1, 0], [0, 1]])
        y = sparse.csr_matrix([[0, 1], [1, 0], [1, 1]])
        w = np.array([3., 1., 2.])
        xx, t, mass = v4.grouped(x, y, w)
        np.testing.assert_allclose(xx.T @ (t * mass[:, None]), (x.T @ sparse.diags(w) @ y).toarray())
        np.testing.assert_allclose(mass, [4., 2.])

    def test_ties_and_per_record_f1(self):
        s = np.array([[1., 0, 2, 0, 1, 0, 0], [0., 4, 1, 2, 6, 3, 5]])
        pred = top_k(s)
        np.testing.assert_array_equal(pred[0], [2, 0, 4, 1, 3])
        y = sparse.csr_matrix(np.eye(7)[[3, 0]])
        np.testing.assert_allclose(evaluate(pred, y)[1], [2 / 6, 0])

    def test_rare_symptom_calibration(self):
        x = sparse.csr_matrix([[1., 0], [1., 0]])
        power = v4.prior_power(x, sparse.eye(2, format="csr"), .1, 100)
        self.assertLess(power[0], 0)
        self.assertGreater(power[1], 0)

    def test_identical_questions_yield_identical_scores(self):
        x = sparse.csr_matrix(np.eye(3)[[1, 0, 1, 2]])
        y = sparse.csr_matrix(np.eye(6)[[1, 2, 3, 4]])
        q = x[[0, 1, 0]]
        config = dict(models={"utility": [1, 2]}, calibration=dict(ridge_reg=60, common=-.05,
                                                                   rare=.1, threshold=100))
        scores = v4.predict(x, y, q, np.eye(3), q, config)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(scores[0], scores[2])


class Fusion(unittest.TestCase):
    def test_vote_needs_both_networks_and_small_margin(self):
        x = sparse.eye(4, format="csr")
        base = np.tile([6., 5., 4., 3., 2., 1.99], (3, 1))
        base[1, -1] = 1.95
        votes = np.zeros_like(base)
        votes[:, -1] = 1.
        other = votes.copy()
        other[2, -1] = 0.
        table = dict(v7=base, v8=base, v9=votes, v9u=other, target_mask=np.zeros(3, bool))
        scores, mask = v10.predict(x, x[:3], table)
        np.testing.assert_array_equal(top_k(scores)[:, 4], [5, 4, 4])
        self.assertFalse(mask.any())

    def test_novel_and_shift_do_not_mix(self):
        x = sparse.eye(3, format="csr")
        base = np.tile(np.arange(6, dtype=float), (3, 1))
        table = dict(v7=base, v8=-base, v9=base, v9u=base, target_mask=[True, False, True])
        scores, mask = v10.predict(x[:1], x, table)
        np.testing.assert_array_equal(mask, [False, True, False])
        np.testing.assert_array_equal(scores[0], -base[0])
        np.testing.assert_array_equal(scores[1:], base[1:])

    def test_knowledge_and_cache(self):
        s, h = v11.knowledge(390, 805, (), None)
        self.assertEqual(np.count_nonzero(np.vstack((s, h)).any(axis=0)), 125)
        for part, count in (("audit", 5311), ("test", 6753)):
            with cache_file(part) as scores:
                self.assertEqual(scores["v7"].shape, (count, 50))
                self.assertEqual(np.intersect1d(scores["user_ids"], scores["train_ids"]).size, 0)
        for name in ("v9", "v9u"):
            with cache_file(name) as params:
                self.assertEqual(params["herbs"].shape, (805, 128))


if __name__ == "__main__":
    unittest.main()
