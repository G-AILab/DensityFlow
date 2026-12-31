"""Phase 2 proxy distillation fine-tuning with black-box ensemble feedback."""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from densityflow.config import FineTuneConfig
from densityflow.models.classifiers import ClassifierNet
from densityflow.models.generator import GeneratorNet


def get_ensemble_agreement(mm_models: Dict[str, Any], x_np: np.ndarray) -> np.ndarray:
    """Compute mean predicted probability P(y=1 | x) across the black-box ensemble."""
    probs_sum = np.zeros(x_np.shape[0], dtype=np.float64)
    n_models = 0
    for model in mm_models.values():
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(x_np)
            probs_sum += p[:, 1]
            n_models += 1
    if n_models == 0:
        raise ValueError("No models in mm_models implement predict_proba().")
    return probs_sum / n_models


def fine_tune_proxy_distillation(
    G: GeneratorNet,
    C_ref: ClassifierNet,
    mm_models: Dict[str, Any],
    train_loader: DataLoader,
    ft_cfg: FineTuneConfig,
    lambda_valid: float,
    lambda_cost: float,
    device: torch.device,
    logger: logging.Logger,
    seed: int = 42,
) -> ClassifierNet:
    """Align generator G with the black-box ensemble via low-query proxy distillation."""
    logger.info("Phase 2: Proxy Distillation Fine-tuning (%d epochs)...", ft_cfg.epochs)

    C_proxy = ClassifierNet(x_dim=C_ref.x_dim, y_dim=C_ref.y_dim, hid=C_ref.hid).to(device)
    C_proxy.load_state_dict(C_ref.state_dict())
    C_proxy.train()
    G.train()

    opt_proxy = torch.optim.AdamW(C_proxy.parameters(), lr=ft_cfg.lr_proxy)
    opt_g = torch.optim.AdamW(G.parameters(), lr=ft_cfg.lr_g)
    mse_loss = nn.MSELoss()

    batch_size = train_loader.batch_size or 64
    ft_loader = DataLoader(train_loader.dataset, batch_size=batch_size, shuffle=True)
    rng = np.random.default_rng(seed)
    total_queries = 0

    for ep in range(ft_cfg.epochs):
        batch_scores = []
        for batch_idx, (xb, yb) in enumerate(ft_loader):
            if batch_idx >= ft_cfg.batches_per_epoch:
                break
            xb = xb.to(device)
            yb = yb.to(device)
            yb_tar = 1 - yb

            with torch.no_grad():
                x_cf_tensor, _ = G(xb, yb_tar)
                x_cf_np = x_cf_tensor.cpu().numpy()

            q_size = min(ft_cfg.query_batch_size, x_cf_np.shape[0])
            indices = rng.choice(x_cf_np.shape[0], size=q_size, replace=False)
            x_query_np = x_cf_np[indices]
            x_query_tensor = x_cf_tensor[indices].detach()
            total_queries += q_size

            mm_scores = get_ensemble_agreement(mm_models, x_query_np)
            mm_targets = torch.tensor(mm_scores, device=device, dtype=torch.float32)

            for _ in range(ft_cfg.inner_iter):
                opt_proxy.zero_grad(set_to_none=True)
                pred_real = C_proxy(xb)
                loss_real = F.cross_entropy(pred_real[:, :2], yb)
                pred_fake = C_proxy(x_query_tensor)
                prob_fake = torch.softmax(pred_fake[:, :2], dim=1)[:, 1]
                loss_distill = mse_loss(prob_fake, mm_targets)
                loss_proxy = loss_real + ft_cfg.distill_weight * loss_distill
                loss_proxy.backward()
                opt_proxy.step()

            for _ in range(ft_cfg.inner_iter):
                opt_g.zero_grad(set_to_none=True)
                x_cf_new, cost_new = G(xb, yb_tar)
                pred_proxy = C_proxy(x_cf_new)
                log_probs = F.log_softmax(pred_proxy[:, :2], dim=1)
                loss_valid = F.nll_loss(log_probs, yb_tar)
                loss_g = lambda_valid * loss_valid + lambda_cost * cost_new.mean()
                loss_g.backward()
                opt_g.step()

            batch_scores.append(float(mm_scores.mean()))

        if (ep + 1) % 5 == 0 or (ep + 1) == ft_cfg.epochs:
            logger.info(
                "  FT Ep %02d/%02d | Queries: %d | Avg P(y=1) on CF: %.3f",
                ep + 1,
                ft_cfg.epochs,
                total_queries,
                float(np.mean(batch_scores)) if batch_scores else 0.0,
            )

    return C_proxy
