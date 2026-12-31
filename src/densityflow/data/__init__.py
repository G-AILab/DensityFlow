"""Data generation and leakage-free dataset splitting utilities."""

from densityflow.data.datamodule import DataBundle, build_datamodule, make_dataloader
from densityflow.data.synthetic import (
    SUPPORTED_DATASETS,
    load_synthetic_dataset,
    make_checkerboard,
    make_concentric_circles,
    make_intertwined_spirals,
)

__all__ = [
    "DataBundle",
    "SUPPORTED_DATASETS",
    "build_datamodule",
    "make_dataloader",
    "load_synthetic_dataset",
    "make_intertwined_spirals",
    "make_concentric_circles",
    "make_checkerboard",
]
