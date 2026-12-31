"""Compute device resolution helpers."""

from __future__ import annotations

import torch


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve a device specification ('auto', 'cuda', 'cuda:0', 'cpu') into a torch.device."""
    spec = (device_spec or "auto").strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(spec)
