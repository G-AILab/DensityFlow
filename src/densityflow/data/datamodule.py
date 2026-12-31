"""Leakage-free train/val/test splitting, feature scaling, and DataLoader creation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from densityflow.config import DataConfig
from densityflow.data.synthetic import load_synthetic_dataset


@dataclass
class DataBundle:
    """Container holding scaled splits, scaler, loaders, and domain bounds."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    clamp_x: float
    x_dim: int
    y_dim: int
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader


def make_dataloader(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader from NumPy feature and label arrays."""
    ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
    effective_drop_last = drop_last and (len(ds) >= batch_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=effective_drop_last,
        num_workers=0,
        pin_memory=pin_memory,
    )


def build_datamodule(
    data_cfg: DataConfig,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> DataBundle:
    """Generate/load data and apply leakage-free train/val/test splitting & scaling.

    StandardScaler and CLAMP_X are fit strictly on the training split (`X_train`)
    so neither validation nor test statistics leak into preprocessing.
    """
    X_raw, y_raw = load_synthetic_dataset(
        name=data_cfg.dataset,
        n_samples=data_cfg.n_samples,
        noise=data_cfg.noise,
        seed=seed,
    )
    y_raw = y_raw.astype(np.int64)

    X_train_full_raw, X_test_raw, y_train_full, y_test = train_test_split(
        X_raw,
        y_raw,
        test_size=data_cfg.test_size,
        random_state=seed,
        stratify=y_raw,
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_full_raw,
        y_train_full,
        test_size=data_cfg.val_size,
        random_state=seed,
        stratify=y_train_full,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    clamp_x = (
        data_cfg.clamp_margin * float(np.max(np.abs(X_train)))
        if X_train.size > 0
        else 2.0
    )

    pin_memory = device.type == "cuda"
    train_loader = make_dataloader(
        X_train, y_train, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=pin_memory
    )
    val_loader = make_dataloader(
        X_val, y_val, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin_memory
    )
    test_loader = make_dataloader(
        X_test, y_test, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin_memory
    )

    return DataBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        clamp_x=clamp_x,
        x_dim=int(X_train.shape[1]),
        y_dim=int(len(np.unique(y_train))),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
