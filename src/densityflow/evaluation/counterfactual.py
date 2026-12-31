"""End-to-end counterfactual trajectory inference and strict-flip verification."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from densityflow.models.generator import GeneratorNet


@torch.no_grad()
def generate_counterfactual_e2e(
    net_g: GeneratorNet,
    net_c1: nn.Module,
    x_src: np.ndarray,
    y_tar: int,
    device: torch.device,
    s_steps: int = 100,
    inference_samples: int = 30,
    inference_noise: float = 0.05,
    clamp_x: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate a continuous counterfactual trajectory from `x_src` toward target class `y_tar`.

    Samples `inference_samples` starting perturbations (with candidate 0 unperturbed),
    integrates them in parallel through the Neural ODE, and selects the valid counterfactual
    minimizing true L2 distance to the original `x_src`.
    """
    g_was_training = net_g.training
    c1_was_training = net_c1.training
    net_g.eval()
    net_c1.eval()

    try:
        bound = net_g.clamp_x if clamp_x is None else clamp_x
        n_samples = max(1, int(inference_samples))

        x_src_t = torch.as_tensor(x_src, dtype=torch.float32, device=device).view(1, -1)
        x_batch = x_src_t.repeat(n_samples, 1)

        if n_samples > 1 and inference_noise > 0.0:
            noise = torch.randn_like(x_batch[1:]) * inference_noise
            x_batch[1:] = torch.clamp(x_batch[1:] + noise, -bound, bound)

        y_tar_t = torch.full((n_samples,), int(y_tar), dtype=torch.long, device=device)
        path_batch = net_g.sample_trajectory(x_batch, y_tar_t, s_steps=s_steps)

        final_points = torch.clamp(path_batch[-1], -bound, bound)
        path_batch[-1] = final_points

        dists = torch.norm(final_points - x_src_t, dim=1)
        logits = net_c1(final_points)[:, :2]
        preds = torch.argmax(logits, dim=-1)

        valid_mask = (preds == int(y_tar)).cpu().numpy()
        costs_np = dists.cpu().numpy()

        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            best_idx = int(valid_indices[np.argmin(costs_np[valid_indices])])
        else:
            best_idx = int(np.argmin(costs_np))

        best_path_np = path_batch[:, best_idx, :].cpu().numpy()
        info = {
            "best_idx": best_idx,
            "is_surrogate_valid": bool(valid_mask[best_idx]),
            "l2_cost": float(costs_np[best_idx]),
        }
    finally:
        net_g.train(g_was_training)
        net_c1.train(c1_was_training)

    return best_path_np, info


def compute_strict_success(
    path: np.ndarray,
    model: Any,
    x_src: Optional[np.ndarray] = None,
) -> int:
    """Return 1 iff `model` flips its predicted class between original `x_src` and `path[-1]`."""
    x0 = path[0] if x_src is None else x_src
    x1 = path[-1]
    y0_pred = np.asarray(model.predict(x0.reshape(1, -1))).ravel()[0]
    y1_pred = np.asarray(model.predict(x1.reshape(1, -1))).ravel()[0]
    return int(y1_pred != y0_pred)
