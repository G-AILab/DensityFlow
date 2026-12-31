"""Fast end-to-end integration test covering CLI parsing and console-only execution."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from densityflow.cli import parse_config
from densityflow.config import ExperimentConfig
from densityflow.pipeline import run_experiment


class TestEndToEndPipeline(unittest.TestCase):
    def test_cli_parse_config_overrides(self) -> None:
        cfg = parse_config(
            [
                "--dataset",
                "moons",
                "--epochs",
                "12",
                "--models",
                "kNN",
                "SVM",
                "--lambda-cost",
                "0.2",
                "0.5",
                "--no-finetune",
            ]
        )
        self.assertEqual(cfg.data.dataset, "moons")
        self.assertEqual(cfg.training.epochs, 12)
        self.assertEqual(cfg.baselines.models, ["kNN", "SVM"])
        self.assertEqual(cfg.training.lambda_cost_grid, [0.2, 0.5])
        self.assertFalse(cfg.finetune.enabled)

    def test_tiny_pipeline_prints_summary_without_writing_files(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="tiny_integration",
            seed=42,
            device="cpu",
        )
        cfg.data.dataset = "moons"
        cfg.data.n_samples = 240
        cfg.baselines.models = ["kNN", "MLP"]
        cfg.baselines.cv = 2
        cfg.baselines.n_jobs = 1
        cfg.model.hidden_dim = 32
        cfg.training.epochs = 4
        cfg.training.batch_size = 32
        cfg.training.warmup_epochs = 1
        cfg.training.lambda_validity_grid = [1.0]
        cfg.training.lambda_cost_grid = [0.2]
        cfg.training.lambda_nod_grid = [0.1]
        cfg.training.val_interval = 2
        cfg.training.log_interval = 2
        cfg.finetune.enabled = True
        cfg.finetune.epochs = 2
        cfg.finetune.inner_iter = 1
        cfg.finetune.batches_per_epoch = 1
        cfg.finetune.query_batch_size = 4
        cfg.evaluation.s_steps = 10
        cfg.evaluation.inference_samples = 4
        cfg.evaluation.max_eval_points = 15
        cfg.evaluation.adversarial_points = 10

        orig_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    report = run_experiment(cfg)
                created = list(Path(tmp).iterdir())
            finally:
                os.chdir(orig_cwd)

        stdout_text = buf.getvalue()
        self.assertEqual(created, [], f"Pipeline unexpectedly wrote files: {created}")
        self.assertIn("FINAL SUMMARY | tiny_integration (moons)", stdout_text)
        self.assertIn("Avg MM Success Rate", stdout_text)
        self.assertEqual(report["dataset"], "moons")
        self.assertIn("kNN", report["baseline_test_accuracy"])
        self.assertIn("MLP", report["baseline_test_accuracy"])
        self.assertGreaterEqual(report["test_metrics"]["total_points"], 1)


if __name__ == "__main__":
    unittest.main()
