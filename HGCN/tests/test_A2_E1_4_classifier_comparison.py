"""Safety checks for the E1-E4 classifier experiments. No patient data required."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import A2_E1_4_classifier_comparison as exp
class ExperimentChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(seed=0, inner_folds=3, logistic_C=[0.01, 0.1],
                        forest_trees=10, forest_depth=[2], forest_leaf=[3],
                        thresholds=[0.3, 0.5, 0.7], pca_components=[2, 3])
        rng = np.random.default_rng(45)
        self.y = np.tile([0, 1], 36)
        self.X = rng.normal(size=(72, 12)) + self.y[:, None] * 0.2
        self.train, self.test = np.arange(60), np.arange(60, 72)

    def test_graph_features_have_known_complete_graph_values(self):
        P = np.full((1, 90, 90), 0.4)
        np.fill_diagonal(P[0], 0)
        graph, edges = exp.graph_features(P)
        self.assertEqual(graph.shape, (1, 184))
        self.assertEqual(edges.shape, (1, 4005))
        np.testing.assert_allclose(graph[0, :90], 0.4)
        np.testing.assert_allclose(graph[0, 90:180], 1)
        np.testing.assert_allclose(graph[0, 180:], [0.4, 0, 1, 0.4], atol=1e-12)
        np.testing.assert_allclose(edges, 0.4)
        empty, _ = exp.graph_features(np.zeros((1, 90, 90)))
        np.testing.assert_array_equal(empty, 0)

    def test_outer_labels_do_not_affect_parameters_or_threshold(self):
        spec = dict(model='rf_reference', tune_threshold=True)
        result = exp.fit_outer(spec, self.X, self.y, self.train, self.test, self.cfg)
        changed = self.y.copy()
        changed[self.test] = 1 - changed[self.test]
        other = exp.fit_outer(spec, self.X, changed, self.train, self.test, self.cfg)
        self.assertEqual(result[3], other[3])
        np.testing.assert_array_equal(result[1], other[1])
        np.testing.assert_array_equal(result[2], other[2])
        self.assertEqual(sorted(set(result[3]['inner_assignment'])), [0, 1, 2])
        self.assertEqual(len(result[3]['inner_probabilities']), len(self.train))

    def test_outer_features_do_not_fit_scaler_or_pca(self):
        spec = dict(model='pca_lr', tune_threshold=False)
        model, _, _, details = exp.fit_outer(spec, self.X, self.y, self.train, self.test, self.cfg)
        changed = self.X.copy()
        changed[self.test] += 10000
        other, _, _, other_details = exp.fit_outer(spec, changed, self.y, self.train, self.test, self.cfg)
        self.assertEqual(details, other_details)
        np.testing.assert_allclose(model['scale'].mean_, self.X[self.train].mean(0))
        np.testing.assert_array_equal(model['scale'].mean_, other['scale'].mean_)
        np.testing.assert_array_equal(model['pca'].components_, other['pca'].components_)

    def test_saved_fit_integrity_rejects_damage(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            f = folder / 'predictions.npz'
            f.write_bytes(b'original')
            exp.atomic_json(folder / 'complete.json', {'sha256': {f.name: exp.sha(f)}})
            self.assertIsNotNone(exp.completion(folder))
            f.write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError, 'damaged'):
                exp.completion(folder)



if __name__ == '__main__':
    with threadpool_limits(limits=1):
        unittest.main()
