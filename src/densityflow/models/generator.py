"""Continuous Neural ODE generator for counterfactual path generation."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint as odeint_normal
from torchdiffeq import odeint_adjoint as odeint


class VelocityFieldNet(nn.Module):
    """Time- and context-conditioned velocity field v_theta(t, x_t, context)."""

    def __init__(self, x_dim: int, context_dim: int, hid: int = 128):
        super().__init__()
        input_dim = x_dim + 1 + context_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.SiLU(),
            nn.Linear(hid, x_dim),
        )

    def forward(self, t: torch.Tensor, x_t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        t_vec = t.expand(x_t.size(0), 1)
        inp = torch.cat([x_t, t_vec, context], dim=1)
        return self.net(inp)


class AugmentedODEFunc(nn.Module):
    """Augmented ODE dynamics tracking state x(t) and kinetic path energy int ||v(t)||^2 dt.

    Holds `emb` as a child module and computes the target embedding inside `forward`
    so `torchdiffeq.odeint_adjoint` propagates gradients to both `v_net` and `emb`.
    """

    def __init__(
        self,
        v_net: VelocityFieldNet,
        emb: nn.Embedding,
        x_src: torch.Tensor,
        y_tar: torch.Tensor,
    ):
        super().__init__()
        self.v_net = v_net
        self.emb = emb
        self.x_src = x_src
        self.y_tar = y_tar

    def forward(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x_t = z_t[:, :-1]
        y_tar_emb = self.emb(self.y_tar)
        context = torch.cat([self.x_src, y_tar_emb], dim=1)
        v_t = self.v_net(t, x_t, context)
        dl_dt = v_t.pow(2).sum(dim=1, keepdim=True)
        return torch.cat([v_t, dl_dt], dim=1)


class _TrajectoryODEFunc(nn.Module):
    """Lightweight inference-only ODE function without path-cost augmentation."""

    def __init__(self, v_net: VelocityFieldNet, context: torch.Tensor):
        super().__init__()
        self.v_net = v_net
        self.context = context

    def forward(self, t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        return self.v_net(t, x_t, self.context)


class GeneratorNet(nn.Module):
    """Neural ODE counterfactual flow generator."""

    def __init__(
        self,
        x_dim: int = 2,
        y_dim: int = 2,
        hid: int = 128,
        emb_dim: int = 16,
        ode_method: str = "dopri5",
        ode_atol_train: float = 1e-3,
        ode_rtol_train: float = 1e-3,
        ode_atol_test: float = 1e-4,
        ode_rtol_test: float = 1e-4,
        clamp_x: float = 2.0,
    ):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.hid = hid
        self.emb_dim = emb_dim
        self.ode_method = ode_method
        self.ode_atol_train = ode_atol_train
        self.ode_rtol_train = ode_rtol_train
        self.ode_atol_test = ode_atol_test
        self.ode_rtol_test = ode_rtol_test
        self.clamp_x = clamp_x

        self.emb = nn.Embedding(y_dim, self.emb_dim)
        self.context_dim = x_dim + self.emb_dim
        self.v_net = VelocityFieldNet(x_dim=x_dim, context_dim=self.context_dim, hid=hid)

    def forward(self, x_src: torch.Tensor, y_tar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Integrate the augmented ODE from t=0 to t=1 returning (x_tar, path_cost)."""
        aug_ode_func = AugmentedODEFunc(self.v_net, self.emb, x_src, y_tar)
        z_0 = F.pad(x_src, (0, 1), "constant", 0.0)
        t_span = torch.tensor([0.0, 1.0], device=x_src.device, dtype=x_src.dtype)
        path_solution = odeint(
            aug_ode_func,
            z_0,
            t_span,
            method=self.ode_method,
            atol=self.ode_atol_train,
            rtol=self.ode_rtol_train,
        )
        z_1 = path_solution[1]
        x_tar = torch.clamp(z_1[:, :-1], -self.clamp_x, self.clamp_x)
        path_cost = z_1[:, -1]
        return x_tar, path_cost

    @torch.no_grad()
    def sample_trajectory(
        self,
        x_batch: torch.Tensor,
        y_tar: torch.Tensor,
        s_steps: int = 100,
    ) -> torch.Tensor:
        """Integrate full trajectories of shape (s_steps, batch_size, x_dim) for inference."""
        y_tar_emb = self.emb(y_tar)
        context = torch.cat([x_batch, y_tar_emb], dim=1)
        ode_func = _TrajectoryODEFunc(self.v_net, context)
        t_span = torch.linspace(0.0, 1.0, s_steps, device=x_batch.device, dtype=x_batch.dtype)
        path_batch = odeint_normal(
            ode_func,
            x_batch,
            t_span,
            method=self.ode_method,
            atol=self.ode_atol_test,
            rtol=self.ode_rtol_test,
        )
        path_batch[-1] = torch.clamp(path_batch[-1], -self.clamp_x, self.clamp_x)
        return path_batch
