"""Synthetic 2D manifold dataset generators for counterfactual benchmarks."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.datasets import make_moons

SUPPORTED_DATASETS = ("spirals", "moons", "circles", "checkerboard")


def make_intertwined_spirals(
    n_samples: int = 3000,
    noise: float = 0.05,
    n_rotations: float = 2.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two intertwined Archimedean spirals."""
    rng = np.random.default_rng(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0

    theta0 = np.sqrt(rng.random(n0)) * n_rotations * 2.0 * np.pi
    r0 = theta0 / (n_rotations * 2.0 * np.pi) * 5.0
    X0 = np.column_stack([r0 * np.cos(theta0), r0 * np.sin(theta0)])

    theta1 = np.sqrt(rng.random(n1)) * n_rotations * 2.0 * np.pi
    r1 = theta1 / (n_rotations * 2.0 * np.pi) * 5.0
    X1 = np.column_stack([r1 * np.cos(theta1 + np.pi), r1 * np.sin(theta1 + np.pi)])

    X0 = X0 + noise * rng.standard_normal((n0, 2))
    X1 = X1 + noise * rng.standard_normal((n1, 2))

    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def make_concentric_circles(
    n_samples: int = 3000,
    noise: float = 0.05,
    factor: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two concentric noisy circles."""
    rng = np.random.default_rng(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0

    angles_outer = 2.0 * np.pi * rng.random(n0)
    radius_outer = 1.0 + noise * rng.standard_normal(n0)
    X0 = np.column_stack(
        [radius_outer * np.cos(angles_outer), radius_outer * np.sin(angles_outer)]
    )

    angles_inner = 2.0 * np.pi * rng.random(n1)
    radius_inner = factor + noise * rng.standard_normal(n1)
    X1 = np.column_stack(
        [radius_inner * np.cos(angles_inner), radius_inner * np.sin(angles_inner)]
    )

    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def make_checkerboard(
    n_samples: int = 3000,
    n_clusters: int = 3,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an n_clusters x n_clusters Gaussian checkerboard dataset."""
    rng = np.random.default_rng(seed)
    total_clusters = n_clusters * n_clusters
    base_per_cluster = n_samples // total_clusters
    remainder = n_samples % total_clusters

    X_list = []
    y_list = []
    cluster_idx = 0
    for i in range(n_clusters):
        for j in range(n_clusters):
            count = base_per_cluster + (1 if cluster_idx < remainder else 0)
            cluster_idx += 1
            if count == 0:
                continue
            label = (i + j) % 2
            center_x = (i + 0.5) / n_clusters * 6.0 - 3.0
            center_y = (j + 0.5) / n_clusters * 6.0 - 3.0
            cluster_x = center_x + noise * rng.standard_normal(count)
            cluster_y = center_y + noise * rng.standard_normal(count)
            X_list.append(np.column_stack([cluster_x, cluster_y]))
            y_list.append(np.full(count, label, dtype=np.int64))

    X = np.vstack(X_list)
    y = np.hstack(y_list)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def load_synthetic_dataset(
    name: str,
    n_samples: int = 3000,
    noise: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one of the built-in synthetic datasets by name."""
    key = name.strip().lower()
    if key == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
        return X.astype(np.float64), y.astype(np.int64)
    if key == "circles":
        return make_concentric_circles(n_samples=n_samples, noise=noise, seed=seed)
    if key == "spirals":
        return make_intertwined_spirals(n_samples=n_samples, noise=noise, seed=seed)
    if key == "checkerboard":
        return make_checkerboard(n_samples=n_samples, noise=noise, seed=seed)
    raise ValueError(
        f"Unknown dataset '{name}'. Supported datasets: {', '.join(SUPPORTED_DATASETS)}"
    )
