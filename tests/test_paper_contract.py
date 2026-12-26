import unittest
from types import SimpleNamespace
import torch
from cgplr.method.history import ClusterHistory, temporal_assignment_stability
from cgplr.method.confidence import estimate_sample_confidence
from cgplr.method.refinement import cluster_adaptive_thresholds
from cgplr.development import split_source, select_configuration
from cgplr.shared_batches import SharedBatchSampler

class PaperContractTests(unittest.TestCase):

    def test_overlap_excludes_current_outliers_from_denominator(self):
        history = ClusterHistory(1)
        history.append([0, 0, 0, 0], [0], [[1.0, 0.0]])
        score = temporal_assignment_stability([1, 1, 1, -1], [1], [[1.0, 0.0]], history)
        torch.testing.assert_close(score, torch.tensor([1.0, 1.0, 1.0, 0.0]))

    def test_missing_history_renormalizes_per_sample(self):
        history = ClusterHistory(1)
        history.append([0, 0, -1, -1], [0], [[1.0, 0.0]])
        result = estimate_sample_confidence([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], [0, 0, 1, 1], history=history, return_details=True)
        expected = (0.5 * result.structural_scores + 0.3 * result.margin_scores) / 0.8
        torch.testing.assert_close(result.weights[2:], expected[2:])

    def test_median_mad_counts(self):
        for h in [7, 8, 9]:
            scores = torch.tensor([0.4] * 8 + [0.5] * (12 - h) + [0.8] * h)
            high, low = cluster_adaptive_thresholds(torch.zeros(20), scores)
            torch.testing.assert_close(high, torch.full((20,), 0.6))
            torch.testing.assert_close(low, torch.full((20,), 0.4))
            self.assertEqual(int((scores >= high).sum()), h)

    def test_development_identity_disjointness(self):
        rows = [(f'{pid:04}_{cam}', pid, cam) for pid in range(751) for cam in [0, 1]]
        dataset = SimpleNamespace(train=rows)
        view, manifest = split_source(dataset, 'fit')
        ids = manifest['identities']
        self.assertEqual([len(ids[k]) for k in ['fit', 'adapt', 'validate']], [451, 150, 150])
        self.assertFalse(set(ids['fit']) & set(ids['validate']))
        self.assertEqual(len(view.query), 150)
        self.assertTrue(all((q[2] != g[2] for q, g in zip(view.query, view.gallery))))

    def test_shared_schedule_is_repeatable(self):
        args = ([0] * 4 + [1] * 4, 64, 4, 3, 17)
        self.assertEqual(list(SharedBatchSampler(*args)), list(SharedBatchSampler(*args)))
        self.assertEqual(len(next(iter(SharedBatchSampler(*args)))), 64)

    def test_selection_uses_paired_validation(self):
        rows = [dict(candidate=c, seed=i, mAP=m, R1=0.8, seconds=5.0) for c, m in [('A', 0.7), ('B', 0.6), ('C', 0.65)] for i in range(1, 6)]
        self.assertEqual(select_configuration(rows), 'A')
        with self.assertRaises(ValueError):
            select_configuration(rows[:-1])
