"""Typed configuration schema and YAML loader for DensityFlow experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml


@dataclass
class DataConfig:
    dataset: str = "spirals"  # spirals | moons | circles | checkerboard
    n_samples: int = 3000
    noise: float = 0.05
    test_size: float = 0.2
    val_size: float = 0.2
    clamp_margin: float = 1.2


@dataclass
class BaselineConfig:
    models: List[str] = field(
        default_factory=lambda: [
            "kNN",
            "MLP",
            "CatBoost",
            "RandomForest",
            "XGBoost",
            "SVM",
            "TabNet",
        ]
    )
    cv: int = 3
    n_jobs: int = 4
    catboost_iterations: int = 500
    catboost_early_stopping_rounds: int = 50
    catboost_threads: int = 3
    tabnet_max_epochs: int = 500
    tabnet_patience: int = 75
    tabnet_batch_size: int = 128
    tabnet_virtual_batch_size: int = 64
    tabnet_lr: float = 2e-2
    tabnet_weight_decay: float = 1e-5


@dataclass
class ModelConfig:
    hidden_dim: int = 128
    emb_dim: int = 16
    c_out_dim: int = 3
    ode_method: str = "dopri5"
    ode_atol_train: float = 1e-3
    ode_rtol_train: float = 1e-3
    ode_atol_test: float = 1e-4
    ode_rtol_test: float = 1e-4


@dataclass
class TrainConfig:
    epochs: int = 800
    batch_size: int = 64
    lr_g: float = 1e-3
    lr_c: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 20
    ema_decay: float = 0.999
    lambda_noise: float = 1.0
    noise_ratio: float = 0.2
    lambda_validity_grid: List[float] = field(default_factory=lambda: [1.0])
    lambda_cost_grid: List[float] = field(default_factory=lambda: [0.2, 0.4, 0.6])
    lambda_nod_grid: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.3])
    alpha_cost: float = 0.0
    val_interval: int = 5
    log_interval: int = 10
    patience: int = 1000
    min_delta: float = 1e-5


@dataclass
class FineTuneConfig:
    enabled: bool = True
    epochs: int = 20
    inner_iter: int = 3
    query_batch_size: int = 8
    batches_per_epoch: int = 3
    lr_proxy: float = 1e-4
    lr_g: float = 5e-5
    distill_weight: float = 2.0


@dataclass
class EvalConfig:
    s_steps: int = 100
    inference_samples: int = 30
    inference_noise: float = 0.05
    max_eval_points: int = 400
    adversarial_points: int = 50
    adversarial_noise_std: float = 0.8


@dataclass
class ExperimentConfig:
    experiment_name: str = "densityflow_exp"
    seed: int = 42
    device: str = "auto"  # auto | cuda | cpu
    data: DataConfig = field(default_factory=DataConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    finetune: FineTuneConfig = field(default_factory=FineTuneConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExperimentConfig":
        raw = dict(raw or {})
        nested_types = {
            "data": DataConfig,
            "baselines": BaselineConfig,
            "model": ModelConfig,
            "training": TrainConfig,
            "finetune": FineTuneConfig,
            "evaluation": EvalConfig,
        }
        valid_top_keys = {f.name for f in fields(cls)}
        unknown_top = set(raw.keys()) - valid_top_keys
        if unknown_top:
            raise ValueError(f"Unknown top-level config keys: {sorted(unknown_top)}")

        kwargs: Dict[str, Any] = {}
        for key, value in raw.items():
            if key in nested_types:
                sub_cls = nested_types[key]
                sub_dict = dict(value or {})
                valid_sub_keys = {f.name for f in fields(sub_cls)}
                unknown_sub = set(sub_dict.keys()) - valid_sub_keys
                if unknown_sub:
                    raise ValueError(
                        f"Unknown keys in config section '{key}': {sorted(unknown_sub)}"
                    )
                kwargs[key] = sub_cls(**sub_dict)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ExperimentConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)
