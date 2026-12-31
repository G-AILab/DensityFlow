"""Phase 1 trainer: alternating NCE classifiers (C1, C2) and Neural ODE flow (G)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from densityflow.config import ModelConfig, TrainConfig
from densityflow.models.classifiers import ClassifierNet, ClassifierNetLite, nod_score
from densityflow.models.ema import EMA
from densityflow.models.generator import GeneratorNet


def warmup_lr(epoch_idx: int, warmup_epochs: int, base_lr: float) -> float:
    """Linear learning rate warmup over the first `warmup_epochs` epochs."""
    if warmup_epochs <= 0:
        return base_lr
    if epoch_idx < warmup_epochs:
        return base_lr * (epoch_idx + 1) / warmup_epochs
    return base_lr


def build_models_and_optimizers(
    x_dim: int,
    y_dim: int,
    clamp_x: float,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    device: torch.device,
) -> Tuple[
    ClassifierNet,
    ClassifierNetLite,
    GeneratorNet,
    EMA,
    EMA,
    EMA,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
    torch.optim.lr_scheduler.LRScheduler,
    torch.optim.lr_scheduler.LRScheduler,
    torch.optim.lr_scheduler.LRScheduler,
]:
    """Instantiate C1, C2, G, their EMA trackers, optimizers, and cosine schedulers."""
    C1 = ClassifierNet(x_dim=x_dim, y_dim=model_cfg.c_out_dim, hid=model_cfg.hidden_dim).to(device)
    C2 = ClassifierNetLite(x_dim=x_dim, y_dim=model_cfg.c_out_dim, hid=model_cfg.hidden_dim).to(
        device
    )
    G = GeneratorNet(
        x_dim=x_dim,
        y_dim=y_dim,
        hid=model_cfg.hidden_dim,
        emb_dim=model_cfg.emb_dim,
        ode_method=model_cfg.ode_method,
        ode_atol_train=model_cfg.ode_atol_train,
        ode_rtol_train=model_cfg.ode_rtol_train,
        ode_atol_test=model_cfg.ode_atol_test,
        ode_rtol_test=model_cfg.ode_rtol_test,
        clamp_x=clamp_x,
    ).to(device)

    ema_c1 = EMA(C1, decay=train_cfg.ema_decay)
    ema_c2 = EMA(C2, decay=train_cfg.ema_decay)
    ema_g = EMA(G, decay=train_cfg.ema_decay)

    opt_c1 = torch.optim.AdamW(C1.parameters(), lr=train_cfg.lr_c, weight_decay=train_cfg.weight_decay)
    opt_c2 = torch.optim.AdamW(C2.parameters(), lr=train_cfg.lr_c, weight_decay=train_cfg.weight_decay)
    opt_g = torch.optim.AdamW(G.parameters(), lr=train_cfg.lr_g, weight_decay=train_cfg.weight_decay)

    t_max = max(1, train_cfg.epochs - train_cfg.warmup_epochs)
    sched_c1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_c1, T_max=t_max, eta_min=train_cfg.min_lr
    )
    sched_c2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_c2, T_max=t_max, eta_min=train_cfg.min_lr
    )
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_g, T_max=t_max, eta_min=train_cfg.min_lr
    )

    return C1, C2, G, ema_c1, ema_c2, ema_g, opt_c1, opt_c2, opt_g, sched_c1, sched_c2, sched_g


def train_epoch(
    net_g: GeneratorNet,
    net_c1: ClassifierNet,
    net_c2: ClassifierNetLite,
    loader: DataLoader,
    opt_g: torch.optim.Optimizer,
    opt_c1: torch.optim.Optimizer,
    opt_c2: torch.optim.Optimizer,
    ema_g: EMA,
    ema_c1: EMA,
    ema_c2: EMA,
    lambda_validity: float,
    lambda_cost: float,
    lambda_noise: float,
    lambda_nod: float,
    noise_ratio: float,
    clamp_x: float,
    device: torch.device,
) -> Dict[str, float]:
    """Run one alternating training epoch for C1, C2, and G."""
    net_g.train()
    net_c1.train()
    net_c2.train()

    stats: Dict[str, List[float]] = {
        k: []
        for k in (
            "loss_g",
            "loss_g_valid",
            "loss_g_cost",
            "l_nod",
            "loss_c1_class",
            "loss_c1_noise",
            "loss_c2_class",
            "loss_c2_noise",
        )
    }

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        yb_tar = 1 - yb
        x_dim = xb.size(1)

        noise_batch_size = max(1, int(xb.size(0) * noise_ratio))
        xb_noise = (torch.rand(noise_batch_size, x_dim, device=device) * 2.0 * clamp_x) - clamp_x
        yb_noise = torch.full((noise_batch_size,), 2, dtype=torch.long, device=device)

        # 1) Train C1
        opt_c1.zero_grad(set_to_none=True)
        loss_c1_class = F.cross_entropy(net_c1(xb), yb)
        loss_c1_noise = F.cross_entropy(net_c1(xb_noise), yb_noise)
        loss_c1 = loss_c1_class + lambda_noise * loss_c1_noise
        loss_c1.backward()
        opt_c1.step()

        # 2) Train C2
        opt_c2.zero_grad(set_to_none=True)
        loss_c2_class = F.cross_entropy(net_c2(xb), yb)
        loss_c2_noise = F.cross_entropy(net_c2(xb_noise), yb_noise)
        loss_c2 = loss_c2_class + lambda_noise * loss_c2_noise
        loss_c2.backward()
        opt_c2.step()

        # 3) Train Generator G
        opt_g.zero_grad(set_to_none=True)
        x_tar, path_cost = net_g(xb, yb_tar)

        logits_tar_c1 = net_c1(x_tar)
        logits_tar_c2 = net_c2(x_tar)
        loss_g_valid_c1 = F.cross_entropy(logits_tar_c1, yb_tar, reduction="none")
        loss_g_valid_c2 = F.cross_entropy(logits_tar_c2, yb_tar, reduction="none")
        loss_g_validity = torch.max(
            torch.stack([loss_g_valid_c1, loss_g_valid_c2], dim=1), dim=1
        )[0].mean()

        nod_c1 = logits_tar_c1[:, 2] - torch.max(logits_tar_c1[:, :2], dim=1)[0]
        nod_c2 = logits_tar_c2[:, 2] - torch.max(logits_tar_c2[:, :2], dim=1)[0]
        nod_scores = torch.max(torch.stack([nod_c1, nod_c2], dim=1), dim=1)[0]
        l_nod = F.relu(nod_scores).mean()

        loss_g_cost = path_cost.mean()
        loss_g = lambda_validity * loss_g_validity + lambda_cost * loss_g_cost + lambda_nod * l_nod
        loss_g.backward()
        opt_g.step()

        ema_g.update()
        ema_c1.update()
        ema_c2.update()

        stats["loss_g"].append(loss_g.item())
        stats["loss_g_valid"].append(loss_g_validity.item())
        stats["loss_g_cost"].append(loss_g_cost.item())
        stats["l_nod"].append(l_nod.item())
        stats["loss_c1_class"].append(loss_c1_class.item())
        stats["loss_c1_noise"].append(loss_c1_noise.item())
        stats["loss_c2_class"].append(loss_c2_class.item())
        stats["loss_c2_noise"].append(loss_c2_noise.item())

    return {k: (float(np.mean(v)) if v else 0.0) for k, v in stats.items()}


@torch.no_grad()
def evaluate_val_losses(
    net_g: GeneratorNet,
    net_c1: ClassifierNet,
    net_c2: ClassifierNetLite,
    ema_g: EMA,
    ema_c1: EMA,
    ema_c2: EMA,
    loader: DataLoader,
    lambda_validity: float,
    lambda_cost: float,
    lambda_noise: float,
    lambda_nod: float,
    noise_ratio: float,
    clamp_x: float,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate EMA shadow weights on `val_loader` using deterministic noise sampling."""
    g_train, c1_train, c2_train = net_g.training, net_c1.training, net_c2.training

    with ema_g.average_parameters(), ema_c1.average_parameters(), ema_c2.average_parameters():
        net_g.eval()
        net_c1.eval()
        net_c2.eval()

        noise_gen = torch.Generator(device=device).manual_seed(seed)
        losses_g: List[float] = []
        losses_c1: List[float] = []
        losses_c2: List[float] = []

        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            yb_tar = 1 - yb
            x_dim = xb.size(1)

            noise_batch_size = max(1, int(xb.size(0) * noise_ratio))
            xb_noise = (
                torch.rand(noise_batch_size, x_dim, generator=noise_gen, device=device)
                * 2.0
                * clamp_x
            ) - clamp_x
            yb_noise = torch.full((noise_batch_size,), 2, dtype=torch.long, device=device)

            loss_c1 = F.cross_entropy(net_c1(xb), yb) + lambda_noise * F.cross_entropy(
                net_c1(xb_noise), yb_noise
            )
            loss_c2 = F.cross_entropy(net_c2(xb), yb) + lambda_noise * F.cross_entropy(
                net_c2(xb_noise), yb_noise
            )

            x_tar, path_cost = net_g(xb, yb_tar)
            loss_g_valid_c1 = F.cross_entropy(net_c1(x_tar), yb_tar, reduction="none")
            loss_g_valid_c2 = F.cross_entropy(net_c2(x_tar), yb_tar, reduction="none")
            loss_g_validity = torch.max(
                torch.stack([loss_g_valid_c1, loss_g_valid_c2], dim=1), dim=1
            )[0].mean()

            nod_scores = torch.max(
                torch.stack([nod_score(net_c1, x_tar), nod_score(net_c2, x_tar)], dim=1), dim=1
            )[0]
            l_nod = F.relu(nod_scores).mean()
            loss_g = (
                lambda_validity * loss_g_validity
                + lambda_cost * path_cost.mean()
                + lambda_nod * l_nod
            )

            losses_g.append(loss_g.item())
            losses_c1.append(loss_c1.item())
            losses_c2.append(loss_c2.item())

    net_g.train(g_train)
    net_c1.train(c1_train)
    net_c2.train(c2_train)

    val_g = float(np.mean(losses_g)) if losses_g else 0.0
    val_c1 = float(np.mean(losses_c1)) if losses_c1 else 0.0
    val_c2 = float(np.mean(losses_c2)) if losses_c2 else 0.0
    return {
        "val_total": val_g + val_c1 + val_c2,
        "val_g": val_g,
        "val_c1": val_c1,
        "val_c2": val_c2,
    }


def train_phase1(
    train_loader: DataLoader,
    val_loader: DataLoader,
    x_dim: int,
    y_dim: int,
    clamp_x: float,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    lambda_validity: float,
    lambda_cost: float,
    lambda_nod: float,
    seed: int,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[ClassifierNet, ClassifierNetLite, GeneratorNet, Dict[str, Any]]:
    """Train Phase 1 DensityFlow models and restore the best synchronized EMA checkpoint."""
    (
        C1,
        C2,
        G,
        ema_c1,
        ema_c2,
        ema_g,
        opt_c1,
        opt_c2,
        opt_g,
        sched_c1,
        sched_c2,
        sched_g,
    ) = build_models_and_optimizers(
        x_dim=x_dim,
        y_dim=y_dim,
        clamp_x=clamp_x,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=device,
    )

    history: Dict[str, List[float]] = {
        "epoch": [],
        "loss_g": [],
        "loss_g_valid": [],
        "loss_g_cost": [],
        "l_nod": [],
        "loss_c1_class": [],
        "loss_c1_noise": [],
        "loss_c2_class": [],
        "loss_c2_noise": [],
        "lr_g": [],
        "lr_c": [],
        "val_epoch": [],
        "val_total": [],
        "val_g": [],
        "val_c1": [],
        "val_c2": [],
    }

    best_val_total = float("inf")
    patience_counter = 0
    val_interval = max(1, train_cfg.val_interval)

    for ep in range(1, train_cfg.epochs + 1):
        if ep <= train_cfg.warmup_epochs:
            lr_g_now = warmup_lr(ep - 1, train_cfg.warmup_epochs, train_cfg.lr_g)
            lr_c_now = warmup_lr(ep - 1, train_cfg.warmup_epochs, train_cfg.lr_c)
            for pg in opt_g.param_groups:
                pg["lr"] = lr_g_now
            for pg in opt_c1.param_groups:
                pg["lr"] = lr_c_now
            for pg in opt_c2.param_groups:
                pg["lr"] = lr_c_now

        ep_stats = train_epoch(
            net_g=G,
            net_c1=C1,
            net_c2=C2,
            loader=train_loader,
            opt_g=opt_g,
            opt_c1=opt_c1,
            opt_c2=opt_c2,
            ema_g=ema_g,
            ema_c1=ema_c1,
            ema_c2=ema_c2,
            lambda_validity=lambda_validity,
            lambda_cost=lambda_cost,
            lambda_noise=train_cfg.lambda_noise,
            lambda_nod=lambda_nod,
            noise_ratio=train_cfg.noise_ratio,
            clamp_x=clamp_x,
            device=device,
        )

        if ep > train_cfg.warmup_epochs:
            sched_g.step()
            sched_c1.step()
            sched_c2.step()

        history["epoch"].append(ep)
        for k, v in ep_stats.items():
            history[k].append(v)
        history["lr_g"].append(float(opt_g.param_groups[0]["lr"]))
        history["lr_c"].append(float(opt_c1.param_groups[0]["lr"]))

        is_best = False
        should_validate = (ep >= train_cfg.warmup_epochs and ep % val_interval == 0) or (
            ep == train_cfg.epochs
        )
        if should_validate:
            val_stats = evaluate_val_losses(
                net_g=G,
                net_c1=C1,
                net_c2=C2,
                ema_g=ema_g,
                ema_c1=ema_c1,
                ema_c2=ema_c2,
                loader=val_loader,
                lambda_validity=lambda_validity,
                lambda_cost=lambda_cost,
                lambda_noise=train_cfg.lambda_noise,
                lambda_nod=lambda_nod,
                noise_ratio=train_cfg.noise_ratio,
                clamp_x=clamp_x,
                seed=seed,
                device=device,
            )
            history["val_epoch"].append(ep)
            for k, v in val_stats.items():
                history[k].append(v)

            if val_stats["val_total"] < best_val_total - train_cfg.min_delta:
                best_val_total = val_stats["val_total"]
                patience_counter = 0
                is_best = True
                ema_g.save_current_shadow_as_best(val_stats["val_g"], force=True)
                ema_c1.save_current_shadow_as_best(val_stats["val_c1"], force=True)
                ema_c2.save_current_shadow_as_best(val_stats["val_c2"], force=True)
            else:
                patience_counter += val_interval

        if ep == 1 or ep % max(1, train_cfg.log_interval) == 0 or ep == train_cfg.epochs:
            marker = " *BEST*" if is_best else ""
            logger.info(
                "  Ep %03d/%03d | G %.4f (Cost %.4f, NOD %.4f) | "
                "C1 (%.4f/%.4f) | C2 (%.4f/%.4f) | LR %.2e%s",
                ep,
                train_cfg.epochs,
                ep_stats["loss_g"],
                ep_stats["loss_g_cost"],
                ep_stats["l_nod"],
                ep_stats["loss_c1_class"],
                ep_stats["loss_c1_noise"],
                ep_stats["loss_c2_class"],
                ep_stats["loss_c2_noise"],
                opt_g.param_groups[0]["lr"],
                marker,
            )

        if patience_counter >= train_cfg.patience and ep > max(100, train_cfg.warmup_epochs):
            logger.info("  Early stopping Phase 1 at epoch %d (best val_total=%.4f)", ep, best_val_total)
            break

    ema_g.apply_best_shadow()
    ema_c1.apply_best_shadow()
    ema_c2.apply_best_shadow()
    logger.info(
        "  Restored best EMA checkpoints (val_g=%.4f, val_c1=%.4f, val_c2=%.4f)",
        ema_g.best_loss,
        ema_c1.best_loss,
        ema_c2.best_loss,
    )
    return C1, C2, G, history
