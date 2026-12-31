"""Command-line interface for running DensityFlow experiments."""

from __future__ import annotations

import argparse
from typing import List, Optional

from densityflow.config import ExperimentConfig
from densityflow.data.synthetic import SUPPORTED_DATASETS
from densityflow.models.baselines import SUPPORTED_BASELINES
from densityflow.pipeline import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="densityflow",
        description="DensityFlow: Density-Guided Continuous Flow for Robust Counterfactual Explanations",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML experiment config (e.g., configs/moons.yaml).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Override experiment name.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=SUPPORTED_DATASETS,
        default=None,
        help="Override synthetic dataset name.",
    )
    parser.add_argument("--n-samples", type=int, default=None, help="Override dataset sample count.")
    parser.add_argument("--noise", type=float, default=None, help="Override dataset noise level.")
    parser.add_argument("--epochs", type=int, default=None, help="Override Phase 1 training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override compute device (auto | cpu | cuda | cuda:0).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_BASELINES,
        default=None,
        help="Override black-box baseline model list.",
    )
    parser.add_argument(
        "--lambda-cost",
        nargs="+",
        type=float,
        default=None,
        help="Override lambda_cost grid values (e.g., --lambda-cost 0.2 0.4).",
    )
    parser.add_argument(
        "--lambda-nod",
        nargs="+",
        type=float,
        default=None,
        help="Override lambda_nod grid values (e.g., --lambda-nod 0.0 0.1).",
    )
    parser.add_argument(
        "--no-finetune",
        action="store_true",
        help="Disable Phase 2 proxy distillation fine-tuning (evaluate Phase 1 only).",
    )
    return parser


def parse_config(argv: Optional[List[str]] = None) -> ExperimentConfig:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()

    if args.experiment_name is not None:
        cfg.experiment_name = args.experiment_name
    elif args.config is None and args.dataset is not None:
        cfg.experiment_name = f"{args.dataset}_run"

    if args.dataset is not None:
        cfg.data.dataset = args.dataset
    if args.n_samples is not None:
        cfg.data.n_samples = args.n_samples
    if args.noise is not None:
        cfg.data.noise = args.noise
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device is not None:
        cfg.device = args.device
    if args.models is not None:
        cfg.baselines.models = list(args.models)
    if args.lambda_cost is not None:
        cfg.training.lambda_cost_grid = list(args.lambda_cost)
    if args.lambda_nod is not None:
        cfg.training.lambda_nod_grid = list(args.lambda_nod)
    if args.no_finetune:
        cfg.finetune.enabled = False

    return cfg


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_config(argv)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
