"""Console logging and formatted experiment summary printing."""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict


def setup_logger(
    name: str = "densityflow",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure a clean stdout logger without writing any log files."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def format_summary(report: Dict[str, Any]) -> str:
    """Format a clean plain-text summary table for console output."""
    test_cf = report["test_metrics"]
    adv = report.get("adversarial_baseline", {})
    adv_rates = adv.get("success_rates", {})
    best = report["best_config"]
    splits = report["splits"]

    lines = [
        "",
        "=" * 72,
        f"FINAL SUMMARY | {report['experiment_name']} ({report['dataset']})",
        "=" * 72,
        f"Splits   : train={splits['train']}, val={splits['val']}, test={splits['test']}",
        f"Device   : {report['device']} | Seed: {report['seed']} | Duration: {report['duration_seconds']:.1f}s",
        f"Best Cfg : lambda_validity={best['lambda_validity']}, "
        f"lambda_cost={best['lambda_cost']}, lambda_nod={best['lambda_nod']} "
        f"(val MM={best['val_mm']:.4f}, val L1={best['val_l1']:.4f})",
        "",
        "--- [ 1. Classifier Test Accuracy ] ---",
        f"  {'C1 (Surrogate)':<16}: {report['surrogate_test_accuracy']['C1']:.4f}",
        f"  {'C2 (Surrogate)':<16}: {report['surrogate_test_accuracy']['C2']:.4f}",
    ]
    for name, acc in report["baseline_test_accuracy"].items():
        lines.append(f"  {name:<16}: {acc:.4f}")

    lines.extend(
        [
            "",
            f"--- [ 2. Counterfactual Evaluation on TEST ({test_cf['total_points']} points) ] ---",
            f"  Avg MM Success Rate (all models) : {test_cf['avg_mm_success_rate']:.4f}",
            f"  Avg L2 Cost                      : {test_cf['avg_l2_cost']:.4f} +/- {test_cf['std_l2_cost']:.4f}",
            f"  Avg L1 Cost                      : {test_cf['avg_l1_cost']:.4f} +/- {test_cf['std_l1_cost']:.4f}",
            f"  Surrogate CF Success (C1 / C2)   : "
            f"{test_cf['classifier_success_rate_c1']:.4f} / {test_cf['classifier_success_rate_c2']:.4f}",
            "",
            f"  {'Model':<14} | {'MM Success':>10} | {'Strict':>8} | {'Adv Noise':>10}",
            f"  {'-' * 14}-+-{'-' * 10}-+-{'-' * 8}-+-{'-' * 10}",
        ]
    )

    for name, mm_rate in test_cf["mm_success_rates"].items():
        strict_rate = test_cf.get(f"strict_success_rate_{name.lower()}", 0.0)
        adv_val = adv_rates.get(name)
        adv_str = f"{adv_val:.4f}" if adv_val is not None else "N/A"
        lines.append(f"  {name:<14} | {mm_rate:>10.4f} | {strict_rate:>8.4f} | {adv_str:>10}")

    lines.extend(
        [
            "",
            f"  Adv. Noise Baseline ({adv.get('total_points', 0)} pts, std={adv.get('noise_std', 0.0)}) "
            f"Avg Success: {adv.get('avg_success_rate', 0.0):.4f} "
            f"(Avg L2: {adv.get('avg_l2_cost', 0.0):.4f})",
            "=" * 72,
        ]
    )
    return "\n".join(lines)
