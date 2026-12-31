# DensityFlow: Density-Guided Continuous Flow for Robust Counterfactual Explanations

This is a PyTorch implementation of the paper "Density-Guided Continuous Flow for Robust Counterfactual Explanations" (DensityFlow).

Accepted via ICML 2026

DensityFlow addresses the challenge of **model multiplicity** in counterfactual explanations by:

- Using **Neural ODEs** to generate continuous counterfactual paths
- Employing **Noise Contrastive Estimation (NCE)** to guide paths through high-density regions
- Producing counterfactuals that remain valid across multiple equally-performing models

### Requirements

- Python 3.9+
- CUDA-compatible GPU (optional, but recommended)

### Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### Quick Start

Execute the script to start the full training and evaluation pipeline:

```bash
python scripts/run_experiment.py --config configs/default.yaml
```

Other synthetic benchmark presets are available under `configs/` (e.g., `moons.yaml`, `spirals.yaml`, `circles.yaml`, `checkerboard.yaml`, `quick_demo.yaml`). You can also override common options from the CLI, e.g.:

```bash
densityflow --config configs/moons.yaml --epochs 100
```

### Note

The experiments in the paper were conducted as 3 (rather than 5) independent runs. We apologize for this oversight.
