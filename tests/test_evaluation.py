"""Tests for counterfactual inference and strict-success evaluation."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from densityflow.evaluation.counterfactual import (
    compute_strict_success,
    generate_counterfactual_e2e,
)
from densityflow.models.classifiers import ClassifierNet
from densityflow.models.generator import GeneratorNet


class _ThresholdModel:
    """Simple binary classifier predicting 1 iff x[:, 0] > 0."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X[:, 0] > 0.0).astype(np.int64)


class TestEvaluation(unittest.TestCase):
    def test_generate_counterfactual_preserves_modes_and_clamps(self) -> None:
        torch.manual_seed(42)
        G = GeneratorNet(x_dim=2, y_dim=2, hid=32, emb_dim=8, clamp_x=1.5)
        C1 = ClassifierNet(x_dim=2, y_dim=3, hid=32)

        G.train()
        C1.eval()

        x_src = np.array([0.2, -0.3], dtype=np.float32)
        path, info = generate_counterfactual_e2e(
            net_g=G,
            net_c1=C1,
            x_src=x_src,
            y_tar=1,
            device=torch.device("cpu"),
            s_steps=10,
            inference_samples=5,
            inference_noise=0.05,
        )

        self.assertEqual(path.shape, (10, 2))
        self.assertTrue(np.all(np.abs(path[-1]) <= 1.5 + 1e-6))
        self.assertAlmostEqual(
            info["l2_cost"], float(np.linalg.norm(path[-1] - x_src)), places=5
        )
        # Modes must remain unchanged
        self.assertTrue(G.training)
        self.assertFalse(C1.training)

    def test_compute_strict_success_uses_original_x_src(self) -> None:
        model = _ThresholdModel()
        x_src = np.array([-0.1, 0.0], dtype=np.float32)  # predicts 0
        # Simulated path whose noisy start crossed boundary (+0.05 -> predicts 1),
        # and end is in target class (+0.5 -> predicts 1).
        path = np.array([[0.05, 0.0], [0.5, 0.0]], dtype=np.float32)

        # Using noisy path[0] erroneously returns 0, while passing x_src correctly returns 1.
        self.assertEqual(compute_strict_success(path, model, x_src=x_src), 1)
        self.assertEqual(compute_strict_success(path, model, x_src=None), 0)


if __name__ == "__main__":
    unittest.main()
