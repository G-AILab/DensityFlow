"""Evaluation metrics for Model Multiplicity robustness and adversarial baselines."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from densityflow.config import EvalConfig
from densityflow.evaluation.counterfactual import (
    compute_strict_success,
    generate_counterfactual_e2e,
)
from densityflow.models.classifiers import predict_proba
from densityflow.models.generator import GeneratorNet


@torch.no_grad()
def evaluate_surrogate_accuracy(
    C1: nn.Module,
    C2: nn.Module,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Compute binary classification accuracy of surrogates C1 and C2 on `X_eval`."""
    results: Dict[str, float] = {}
    xs_t = torch.as_tensor(X_eval, dtype=torch.float32, device=device)

    for name, net in (("C1", C1), ("C2", C2)):
        was_training = net.training
        net.eval()
        try:
            preds = torch.argmax(net(xs_t)[:, :2], dim=-1).cpu().numpy()
            results[name] = float((preds == y_eval).mean())
        finally:
            net.train(was_training)

    return results


def evaluate_split(
    C1: nn.Module,
    C2: nn.Module,
    G: GeneratorNet,
    eval_models: Dict[str, Any],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    eval_cfg: EvalConfig,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate counterfactual generation across the black-box ensemble on a data split."""
    rng = np.random.default_rng(seed)
    n_eval = min(eval_cfg.max_eval_points, len(X_eval))
    eval_indices = rng.choice(len(X_eval), size=n_eval, replace=False)

    strict_success_counts = {name: 0 for name in eval_models}
    mm_success_records: Dict[str, List[float]] = {name: [] for name in eval_models}
    classifier_success_c1 = 0
    classifier_success_c2 = 0
    l1_costs: List[float] = []
    l2_costs: List[float] = []
    total_points = 0

    for idx in eval_indices:
        xs = X_eval[idx]
        ys = int(y_eval[idx])

        # Filter to points where all black-box models agree with the ground-truth label
        orig_preds = {
            name: int(np.asarray(model.predict(xs.reshape(1, -1))).ravel()[0])
            for name, model in eval_models.items()
        }
        if not all(pred == ys for pred in orig_preds.values()):
            continue

        y_tar = 1 - ys
        path, _ = generate_counterfactual_e2e(
            net_g=G,
            net_c1=C1,
            x_src=xs,
            y_tar=y_tar,
            device=device,
            s_steps=eval_cfg.s_steps,
            inference_samples=eval_cfg.inference_samples,
            inference_noise=eval_cfg.inference_noise,
        )
        x_tar = path[-1]

        p_after_c1 = predict_proba(C1, x_tar[None, :], device=device)[0]
        p_after_c2 = predict_proba(C2, x_tar[None, :], device=device)[0]
        classifier_success_c1 += int(np.argmax(p_after_c1[:2]) == y_tar)
        classifier_success_c2 += int(np.argmax(p_after_c2[:2]) == y_tar)

        l1_costs.append(float(np.linalg.norm(xs - x_tar, ord=1)))
        l2_costs.append(float(np.linalg.norm(xs - x_tar, ord=2)))

        for name, model in eval_models.items():
            strict_success_counts[name] += compute_strict_success(path, model, x_src=xs)
            pred_cf = int(np.asarray(model.predict(x_tar.reshape(1, -1))).ravel()[0])
            success = 1.0 if (orig_preds[name] == ys and pred_cf == y_tar) else 0.0
            mm_success_records[name].append(success)

        total_points += 1

    metrics: Dict[str, Any] = {"total_points": total_points}
    if total_points > 0:
        metrics["classifier_success_rate_c1"] = classifier_success_c1 / total_points
        metrics["classifier_success_rate_c2"] = classifier_success_c2 / total_points
        for name in eval_models:
            metrics[f"strict_success_rate_{name.lower()}"] = (
                strict_success_counts[name] / total_points
            )
    else:
        metrics["classifier_success_rate_c1"] = 0.0
        metrics["classifier_success_rate_c2"] = 0.0
        for name in eval_models:
            metrics[f"strict_success_rate_{name.lower()}"] = 0.0

    if l1_costs:
        metrics["avg_l1_cost"] = float(np.mean(l1_costs))
        metrics["std_l1_cost"] = float(np.std(l1_costs))
        metrics["avg_l2_cost"] = float(np.mean(l2_costs))
        metrics["std_l2_cost"] = float(np.std(l2_costs))
    else:
        metrics["avg_l1_cost"] = 0.0
        metrics["std_l1_cost"] = 0.0
        metrics["avg_l2_cost"] = 0.0
        metrics["std_l2_cost"] = 0.0

    mm_success_rates = {
        name: (float(np.mean(rec)) if rec else 0.0) for name, rec in mm_success_records.items()
    }
    metrics["mm_success_rates"] = mm_success_rates
    metrics["avg_mm_success_rate"] = (
        float(np.mean(list(mm_success_rates.values()))) if mm_success_rates else 0.0
    )

    return metrics


def evaluate_adversarial_baseline(
    eval_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_points: int = 50,
    noise_std: float = 0.8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a random Gaussian perturbation baseline across all black-box models."""
    rng = np.random.default_rng(seed)
    success_counts = {name: 0 for name in eval_models}
    l2_costs: List[float] = []
    total = 0

    for idx in rng.permutation(len(X_test)):
        x_src = X_test[idx]
        y_src = int(y_test[idx])

        if not all(
            int(np.asarray(m.predict(x_src.reshape(1, -1))).ravel()[0]) == y_src
            for m in eval_models.values()
        ):
            continue

        y_tar = 1 - y_src
        delta = rng.normal(0.0, noise_std, size=x_src.shape).astype(x_src.dtype)
        x_adv = x_src + delta
        l2_costs.append(float(np.linalg.norm(delta, ord=2)))

        for name, model in eval_models.items():
            pred_adv = int(np.asarray(model.predict(x_adv.reshape(1, -1))).ravel()[0])
            if pred_adv == y_tar:
                success_counts[name] += 1

        total += 1
        if total >= n_points:
            break

    rates = {name: (count / total if total > 0 else 0.0) for name, count in success_counts.items()}
    return {
        "total_points": total,
        "noise_std": noise_std,
        "avg_l2_cost": float(np.mean(l2_costs)) if l2_costs else 0.0,
        "success_rates": rates,
        "avg_success_rate": float(np.mean(list(rates.values()))) if rates else 0.0,
    }
