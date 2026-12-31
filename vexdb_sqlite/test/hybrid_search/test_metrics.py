import math
import unittest

from vexdb_sqlite.benchmarks.hybrid_search.evaluate import metrics


class MetricTests(unittest.TestCase):
    def test_cutoff_multiple_labels_and_rank_discount(self):
        ids = [1, 2, 3, 4, 5, 6]
        labels = [2, 6]
        self.assertEqual(metrics(ids, labels, 1), {"recall@1": 0, "mrr@1": 0, "ndcg@1": 0})
        top5 = metrics(ids, labels, 5)
        self.assertEqual(top5["recall@5"], 0.5)
        self.assertEqual(top5["mrr@5"], 0.5)
        self.assertAlmostEqual(top5["ndcg@5"], 1 / (math.log2(3) + 1))
        self.assertEqual(metrics(ids, labels, 10)["recall@10"], 1)
        self.assertAlmostEqual(metrics(ids, ids, 5)["ndcg@5"], 1)
