"""Tests for synthetic data generation, leakage-free splitting, and config loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from densityflow.config import DataConfig, ExperimentConfig
from densityflow.data.datamodule import build_datamodule
from densityflow.data.synthetic import SUPPORTED_DATASETS, load_synthetic_dataset


class TestSyntheticDataAndConfig(unittest.TestCase):
    def test_all_synthetic_datasets_even_and_odd_sizes(self) -> None:
        for name in SUPPORTED_DATASETS:
            for n_samples in (200, 201):
                X, y = load_synthetic_dataset(name, n_samples=n_samples, noise=0.05, seed=42)
                self.assertEqual(X.shape, (n_samples, 2), f"Wrong X shape for {name} (n={n_samples})")
                self.assertEqual(y.shape, (n_samples,), f"Wrong y shape for {name} (n={n_samples})")
                self.assertEqual(set(np.unique(y).tolist()), {0, 1})
                self.assertTrue(np.all(np.isfinite(X)))

    def test_unknown_dataset_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_synthetic_dataset("unknown_dataset")

    def test_datamodule_has_no_scaler_or_clamp_leakage(self) -> None:
        cfg = DataConfig(dataset="moons", n_samples=500, noise=0.05, test_size=0.2, val_size=0.2)
        bundle = build_datamodule(cfg, batch_size=32, seed=42, device=torch.device("cpu"))

        # StandardScaler fitted strictly on X_train => mean ~ 0, std ~ 1 on X_train
        np.testing.assert_allclose(bundle.X_train.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(bundle.X_train.std(axis=0), 1.0, atol=1e-5)

        # CLAMP_X must match clamp_margin * max(|X_train|)
        expected_clamp = cfg.clamp_margin * float(np.max(np.abs(bundle.X_train)))
        self.assertAlmostEqual(bundle.clamp_x, expected_clamp, places=6)

        # Verify split counts sum to n_samples
        self.assertEqual(len(bundle.X_train) + len(bundle.X_val) + len(bundle.X_test), 500)
        self.assertEqual(bundle.x_dim, 2)
        self.assertEqual(bundle.y_dim, 2)

    def test_config_yaml_roundtrip_and_validation(self) -> None:
        cfg = ExperimentConfig(experiment_name="unit_test")
        cfg.data.dataset = "circles"
        cfg.training.epochs = 12

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.yaml"
            cfg.save_yaml(p)
            loaded = ExperimentConfig.from_yaml(p)
            self.assertEqual(loaded.experiment_name, "unit_test")
            self.assertEqual(loaded.data.dataset, "circles")
            self.assertEqual(loaded.training.epochs, 12)

        with self.assertRaises(ValueError):
            ExperimentConfig.from_dict({"nonexistent_key": 123})


if __name__ == "__main__":
    unittest.main()
