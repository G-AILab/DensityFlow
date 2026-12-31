"""Density-aware NCE surrogate classifiers and out-of-distribution scoring."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassifierNet(nn.Module):
    """Spectral-normalized MLP classifier with LayerNorm for 3-class NCE (classes + noise)."""

    def __init__(self, x_dim: int = 2, y_dim: int = 3, hid: int = 128):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.hid = hid
        self.fc1 = nn.utils.spectral_norm(nn.Linear(x_dim, hid))
        self.ln1 = nn.LayerNorm(hid)
        self.fc2 = nn.utils.spectral_norm(nn.Linear(hid, hid))
        self.ln2 = nn.LayerNorm(hid)
        self.fc3 = nn.utils.spectral_norm(nn.Linear(hid, hid))
        self.ln3 = nn.LayerNorm(hid)
        self.fc4 = nn.Linear(hid, y_dim)

        nn.init.xavier_normal_(self.fc1.weight, gain=0.5)
        nn.init.xavier_normal_(self.fc2.weight, gain=0.5)
        nn.init.xavier_normal_(self.fc3.weight, gain=0.5)
        nn.init.xavier_normal_(self.fc4.weight, gain=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
        nn.init.zeros_(self.fc4.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        h = F.silu(self.ln3(self.fc3(h)))
        return self.fc4(h)


class ClassifierNetLite(nn.Module):
    """Lightweight ReLU MLP surrogate providing architectural diversity alongside ClassifierNet."""

    def __init__(self, x_dim: int = 2, y_dim: int = 3, hid: int = 128):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.hid = hid
        self.net = nn.Sequential(
            nn.Linear(x_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, y_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)


def nod_score(net_c: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Compute Negative-Over-Data (NOD) density score: logit_noise - max(logit_real).

    Positive scores indicate low-density / out-of-distribution regions;
    negative scores indicate high-density real-data manifold regions.
    """
    if x.dim() == 1:
        x = x.unsqueeze(0)
    logits = net_c(x)
    logit_noise = logits[:, 2]
    logit_real_max, _ = torch.max(logits[:, :2], dim=1)
    return logit_noise - logit_real_max


@torch.no_grad()
def predict_proba(
    net_c: nn.Module,
    x_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict full 3-class softmax probabilities without mutating module train/eval mode."""
    was_training = net_c.training
    net_c.eval()
    try:
        xs = torch.as_tensor(x_np, dtype=torch.float32, device=device)
        if xs.dim() == 1:
            xs = xs.unsqueeze(0)
        probs = torch.softmax(net_c(xs), dim=-1).detach().cpu().numpy()
    finally:
        net_c.train(was_training)
    return probs
