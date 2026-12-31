"""End-to-end DensityFlow experiment orchestration pipeline (console-only output)."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Tuple

from densityflow.config import ExperimentConfig
from densityflow.data.datamodule import build_datamodule
from densityflow.evaluation.metrics import (
    evaluate_adversarial_baseline,
    evaluate_split,
    evaluate_surrogate_accuracy,
)
from densityflow.models.baselines import train_baselines
from densityflow.models.classifiers import ClassifierNet, ClassifierNetLite
from densityflow.models.generator import GeneratorNet
from densityflow.training.finetune import fine_tune_proxy_distillation
from densityflow.training.trainer import train_phase1
from densityflow.utils.device import resolve_device
from densityflow.utils.logging import format_summary, setup_logger
from densityflow.utils.seed import set_seed


def run_experiment(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Run the complete DensityFlow pipeline and print logs & summary to stdout."""
    t_start = time.time()

    logger = setup_logger("densityflow")
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    logger.info("=" * 64)
    logger.info("DensityFlow Experiment: %s", cfg.experiment_name)
    logger.info("Device: %s | Seed: %d | Dataset: %s", device, cfg.seed, cfg.data.dataset)
    logger.info("=" * 64)

    # 1. Data
    data = build_datamodule(
        data_cfg=cfg.data,
        batch_size=cfg.training.batch_size,
        seed=cfg.seed,
        device=device,
    )
    logger.info(
        "Splits: train=%d, val=%d, test=%d | x_dim=%d | clamp_x=%.3f",
        len(data.X_train),
        len(data.X_val),
        len(data.X_test),
        data.x_dim,
        data.clamp_x,
    )

    # 2. Black-box baseline ensemble
    mm_models, baseline_test_acc = train_baselines(
        data=data,
        cfg=cfg.baselines,
        seed=cfg.seed,
        device=device,
        logger=logger,
    )

    # 3. Hyperparameter grid search (validated strictly on X_val)
    best_J = -float("inf")
    best_val_mm = -1.0
    best_val_l1 = float("inf")
    best_config: Tuple[float, float, float] = (1.0, 0.2, 0.1)
    best_state: Dict[str, Any] = {}
    grid_results = []

    grid_combos = [
        (lv, lc, ln)
        for lv in cfg.training.lambda_validity_grid
        for lc in cfg.training.lambda_cost_grid
        for ln in cfg.training.lambda_nod_grid
    ]
    logger.info("Starting grid search over %d configuration(s)...", len(grid_combos))

    for run_idx, (lv, lc, ln) in enumerate(grid_combos, start=1):
        logger.info("-" * 64)
        logger.info(
            "[Grid %d/%d] lambda_validity=%.3f, lambda_cost=%.3f, lambda_nod=%.3f",
            run_idx,
            len(grid_combos),
            lv,
            lc,
            ln,
        )
        set_seed(cfg.seed + run_idx - 1)

        C1, C2, G, _ = train_phase1(
            train_loader=data.train_loader,
            val_loader=data.val_loader,
            x_dim=data.x_dim,
            y_dim=data.y_dim,
            clamp_x=data.clamp_x,
            model_cfg=cfg.model,
            train_cfg=cfg.training,
            lambda_validity=lv,
            lambda_cost=lc,
            lambda_nod=ln,
            seed=cfg.seed,
            device=device,
            logger=logger,
        )

        pre_ft_val_metrics = evaluate_split(
            C1=C1,
            C2=C2,
            G=G,
            eval_models=mm_models,
            X_eval=data.X_val,
            y_eval=data.y_val,
            eval_cfg=cfg.evaluation,
            device=device,
            seed=cfg.seed,
        )
        logger.info(
            "  [Val Phase 1] MM=%.4f | L2=%.4f | L1=%.4f",
            pre_ft_val_metrics["avg_mm_success_rate"],
            pre_ft_val_metrics["avg_l2_cost"],
            pre_ft_val_metrics["avg_l1_cost"],
        )

        if cfg.finetune.enabled:
            C1 = fine_tune_proxy_distillation(
                G=G,
                C_ref=C1,
                mm_models=mm_models,
                train_loader=data.train_loader,
                ft_cfg=cfg.finetune,
                lambda_valid=lv,
                lambda_cost=lc,
                device=device,
                logger=logger,
                seed=cfg.seed,
            )

        val_metrics = evaluate_split(
            C1=C1,
            C2=C2,
            G=G,
            eval_models=mm_models,
            X_eval=data.X_val,
            y_eval=data.y_val,
            eval_cfg=cfg.evaluation,
            device=device,
            seed=cfg.seed,
        )
        val_mm = val_metrics["avg_mm_success_rate"]
        val_l1 = val_metrics["avg_l1_cost"]
        J = val_mm - cfg.training.alpha_cost * val_l1
        logger.info(
            "  [Val Final  ] MM=%.4f | L2=%.4f | L1=%.4f | J=%.4f",
            val_mm,
            val_metrics["avg_l2_cost"],
            val_l1,
            J,
        )

        grid_results.append(
            {
                "lambda_validity": lv,
                "lambda_cost": lc,
                "lambda_nod": ln,
                "val_mm_pre_finetune": pre_ft_val_metrics["avg_mm_success_rate"],
                "val_l2_pre_finetune": pre_ft_val_metrics["avg_l2_cost"],
                "val_mm": val_mm,
                "val_l2": val_metrics["avg_l2_cost"],
                "val_l1": val_l1,
                "J": J,
            }
        )

        if J > best_J:
            best_J = J
            best_val_mm = val_mm
            best_val_l1 = val_l1
            best_config = (lv, lc, ln)
            best_state = {
                "C1": copy.deepcopy(C1.state_dict()),
                "C2": copy.deepcopy(C2.state_dict()),
                "G": copy.deepcopy(G.state_dict()),
            }

    # 4. Restore best validated state for final TEST evaluation
    logger.info("=" * 64)
    logger.info(
        "Evaluating best config (lv=%.3f, lc=%.3f, ln=%.3f; val MM=%.4f, val L1=%.4f) on TEST",
        best_config[0],
        best_config[1],
        best_config[2],
        best_val_mm,
        best_val_l1,
    )
    C1 = ClassifierNet(
        x_dim=data.x_dim, y_dim=cfg.model.c_out_dim, hid=cfg.model.hidden_dim
    ).to(device)
    C2 = ClassifierNetLite(
        x_dim=data.x_dim, y_dim=cfg.model.c_out_dim, hid=cfg.model.hidden_dim
    ).to(device)
    G = GeneratorNet(
        x_dim=data.x_dim,
        y_dim=data.y_dim,
        hid=cfg.model.hidden_dim,
        emb_dim=cfg.model.emb_dim,
        ode_method=cfg.model.ode_method,
        ode_atol_train=cfg.model.ode_atol_train,
        ode_rtol_train=cfg.model.ode_rtol_train,
        ode_atol_test=cfg.model.ode_atol_test,
        ode_rtol_test=cfg.model.ode_rtol_test,
        clamp_x=data.clamp_x,
    ).to(device)
    C1.load_state_dict(best_state["C1"])
    C2.load_state_dict(best_state["C2"])
    G.load_state_dict(best_state["G"])

    surrogate_test_acc = evaluate_surrogate_accuracy(C1, C2, data.X_test, data.y_test, device)
    test_metrics = evaluate_split(
        C1=C1,
        C2=C2,
        G=G,
        eval_models=mm_models,
        X_eval=data.X_test,
        y_eval=data.y_test,
        eval_cfg=cfg.evaluation,
        device=device,
        seed=cfg.seed,
    )
    adv_baseline = evaluate_adversarial_baseline(
        eval_models=mm_models,
        X_test=data.X_test,
        y_test=data.y_test,
        n_points=cfg.evaluation.adversarial_points,
        noise_std=cfg.evaluation.adversarial_noise_std,
        seed=cfg.seed,
    )

    duration = time.time() - t_start
    report: Dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "dataset": cfg.data.dataset,
        "seed": cfg.seed,
        "device": str(device),
        "duration_seconds": duration,
        "splits": {
            "train": int(len(data.X_train)),
            "val": int(len(data.X_val)),
            "test": int(len(data.X_test)),
        },
        "clamp_x": float(data.clamp_x),
        "best_config": {
            "lambda_validity": best_config[0],
            "lambda_cost": best_config[1],
            "lambda_nod": best_config[2],
            "val_mm": best_val_mm,
            "val_l1": best_val_l1,
            "J": best_J,
        },
        "grid_results": grid_results,
        "surrogate_test_accuracy": surrogate_test_acc,
        "baseline_test_accuracy": baseline_test_acc,
        "test_metrics": test_metrics,
        "adversarial_baseline": adv_baseline,
    }

    print(format_summary(report), flush=True)
    return report
