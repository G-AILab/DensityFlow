"""Black-box baseline classifier ensemble for Model Multiplicity evaluation."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from densityflow.config import BaselineConfig
from densityflow.data.datamodule import DataBundle

SUPPORTED_BASELINES = (
    "kNN",
    "MLP",
    "CatBoost",
    "RandomForest",
    "XGBoost",
    "SVM",
    "TabNet",
)


def _train_knn(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    del seed
    grid = {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]}
    model = GridSearchCV(KNeighborsClassifier(), grid, cv=cfg.cv, n_jobs=cfg.n_jobs)
    model.fit(data.X_train, data.y_train)
    return model


def _train_mlp(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    grid = {
        "hidden_layer_sizes": [
            (64, 64),
            (128, 64),
            (128, 64, 64),
            (128, 64, 64, 128),
        ],
        "alpha": [1e-4, 1e-3, 1e-2],
    }
    base = MLPClassifier(max_iter=500, random_state=seed, early_stopping=True)
    model = GridSearchCV(base, grid, cv=cfg.cv, n_jobs=cfg.n_jobs)
    model.fit(data.X_train, data.y_train)
    return model


def _train_catboost(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    from catboost import CatBoostClassifier

    grid = {
        "depth": [4, 6, 8],
        "learning_rate": [0.03, 0.1],
        "l2_leaf_reg": [3, 5, 7],
    }
    base = CatBoostClassifier(
        iterations=cfg.catboost_iterations,
        random_seed=seed,
        verbose=0,
        early_stopping_rounds=cfg.catboost_early_stopping_rounds,
        thread_count=cfg.catboost_threads,
        allow_writing_files=False,
    )
    model = GridSearchCV(base, grid, cv=cfg.cv, n_jobs=min(cfg.n_jobs, 3))
    model.fit(data.X_train, data.y_train, eval_set=(data.X_val, data.y_val))
    return model


def _train_rf(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    grid = {
        "n_estimators": [100, 300],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
    }
    base = RandomForestClassifier(random_state=seed)
    model = GridSearchCV(base, grid, cv=cfg.cv, n_jobs=cfg.n_jobs)
    model.fit(data.X_train, data.y_train)
    return model


def _train_xgboost(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    import xgboost as xgb

    grid = {
        "n_estimators": [100, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.03, 0.1],
    }
    base = xgb.XGBClassifier(
        random_state=seed,
        eval_metric="logloss",
        n_jobs=2,
    )
    model = GridSearchCV(base, grid, cv=cfg.cv, n_jobs=cfg.n_jobs)
    model.fit(data.X_train, data.y_train)
    return model


def _train_svm(data: DataBundle, cfg: BaselineConfig, seed: int) -> Any:
    grid = {"C": [1, 10, 100], "gamma": [0.1, 1, 10, 100]}
    base = SVC(kernel="rbf", probability=True, random_state=seed)
    model = GridSearchCV(base, grid, cv=cfg.cv, n_jobs=cfg.n_jobs)
    model.fit(data.X_train, data.y_train)
    return model


def _train_tabnet(
    data: DataBundle,
    cfg: BaselineConfig,
    seed: int,
    device: torch.device,
) -> Any:
    from pytorch_tabnet.tab_model import TabNetClassifier

    model = TabNetClassifier(
        optimizer_fn=torch.optim.AdamW,
        optimizer_params=dict(lr=cfg.tabnet_lr, weight_decay=cfg.tabnet_weight_decay),
        scheduler_params={"mode": "max", "patience": 5, "factor": 0.5},
        scheduler_fn=torch.optim.lr_scheduler.ReduceLROnPlateau,
        mask_type="sparsemax",
        device_name=str(device),
        seed=seed,
        verbose=0,
    )
    model.fit(
        X_train=data.X_train,
        y_train=data.y_train,
        eval_set=[(data.X_val, data.y_val)],
        eval_name=["val"],
        max_epochs=cfg.tabnet_max_epochs,
        patience=cfg.tabnet_patience,
        batch_size=cfg.tabnet_batch_size,
        virtual_batch_size=cfg.tabnet_virtual_batch_size,
        num_workers=0,
        drop_last=False,
        eval_metric=["accuracy"],
    )
    return model


def train_baselines(
    data: DataBundle,
    cfg: BaselineConfig,
    seed: int,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Train all configured black-box baseline classifiers strictly on `X_train`.

    Models with early stopping (`CatBoost`, `TabNet`) monitor `(X_val, y_val)` exclusively.
    """
    trainers = {
        "kNN": lambda: _train_knn(data, cfg, seed),
        "MLP": lambda: _train_mlp(data, cfg, seed),
        "CatBoost": lambda: _train_catboost(data, cfg, seed),
        "RandomForest": lambda: _train_rf(data, cfg, seed),
        "XGBoost": lambda: _train_xgboost(data, cfg, seed),
        "SVM": lambda: _train_svm(data, cfg, seed),
        "TabNet": lambda: _train_tabnet(data, cfg, seed, device),
    }

    models: Dict[str, Any] = {}
    test_accuracies: Dict[str, float] = {}

    for name in cfg.models:
        if name not in trainers:
            raise ValueError(
                f"Unknown baseline model '{name}'. Supported: {', '.join(SUPPORTED_BASELINES)}"
            )
        logger.info("Training baseline model: %s", name)
        model = trainers[name]()
        preds = np.asarray(model.predict(data.X_test)).ravel()
        acc = float(accuracy_score(data.y_test, preds))
        models[name] = model
        test_accuracies[name] = acc

        extra = f" | best_params={model.best_params_}" if hasattr(model, "best_params_") else ""
        logger.info("  %-12s | test_acc=%.4f%s", name, acc, extra)

    return models, test_accuracies
