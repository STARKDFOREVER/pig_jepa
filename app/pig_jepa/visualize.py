"""
Publication-Grade Diagnostic & Benchmark Visualization Suite for PIG-VJEPA2.

Reads `train_metrics.csv` and/or `benchmark_results.csv` and generates clean,
high-resolution multi-panel PNG figures matching the monograph color palette.

Usage:
    python3 app/pig_jepa/visualize.py --train-csv runs/pig_jepa_ac/train_metrics.csv --out runs/pig_jepa_ac/train_dashboard.png
    python3 app/pig_jepa/visualize.py --bench-csv runs/benchmark/benchmark_results.csv --out runs/benchmark/bench_chart.png
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

NAVY = "#123456"
STEEL = "#245E8A"
AMBER = "#B24C24"
SLATE = "#475569"


def load_csv(path: str | Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_training_dashboard(train_csv: str | Path, out_png: str | Path) -> None:
    rows = load_csv(train_csv)
    if not rows:
        raise ValueError(f"Empty CSV file: {train_csv}")
    steps = np.array([int(r["step"]) for r in rows])
    val_mse = np.array([float(r["val_mse"]) for r in rows])
    inv_res = np.array([float(r["inv_res_norm"]) for r in rows])
    rho = np.array([float(r["contraction_rho"]) for r in rows])
    gamma = np.array([float(r["gamma_plast"]) for r in rows])
    active_slots = np.array([float(r["active_slots"]) for r in rows])
    budget = np.array([float(r["budget"]) for r in rows])
    phase = np.array([int(r["phase"]) for r in rows])

    p2_idx = np.where(phase == 2)[0]
    p2_step = int(steps[p2_idx[0]]) if len(p2_idx) > 0 else None

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)

    axes[0, 0].plot(steps, val_mse, color=NAVY, lw=1.8, label="Task Value MSE")
    axes[0, 0].plot(steps, inv_res, color=AMBER, lw=1.4, ls="--", label="Multimodal Inversion Residual")
    axes[0, 0].set_title("Task Value Error & Multimodal Residual")
    axes[0, 0].set_ylabel("Error / Residual")
    axes[0, 0].legend(fontsize=8.5)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(steps, rho, color=STEEL, lw=1.8, label="Contraction Ratio rho")
    axes[0, 1].plot(steps, gamma, color=AMBER, lw=1.5, label="Surprise Plasticity gamma_plast")
    axes[0, 1].set_title("Closed-Loop Contraction & Surprise Plasticity")
    axes[0, 1].set_ylim(-0.05, 1.08)
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].step(steps, active_slots, where="post", color=NAVY, lw=2.0, label="Active Metric Slots")
    axes[1, 0].set_title("Adaptive Physical Metric Sparsity (Active Slots)")
    axes[1, 0].set_xlabel("Interaction Step t")
    axes[1, 0].set_ylabel("Active Slots")
    axes[1, 0].legend(fontsize=8.5)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(steps, budget, color=STEEL, lw=2.0, label="Energy Budget B(t)")
    axes[1, 1].axhline(35.0, color=AMBER, ls=":", lw=1.1, label="Warning Threshold")
    axes[1, 1].set_title("Non-Equilibrium Thermodynamic Survival Budget B(t)")
    axes[1, 1].set_xlabel("Interaction Step t")
    axes[1, 1].set_ylabel("Energy Reserve B(t)")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    if p2_step is not None:
        for ax in axes.flat:
            ax.axvline(p2_step, color="crimson", ls="--", lw=1.0, alpha=0.75)

    plt.suptitle("Physical-Monism PIG-VJEPA2 Four-Timescale Training Diagnostics", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    print(f"[SAVED] Training dashboard saved to {out_png}")


def plot_benchmark_bars(bench_csv: str | Path, out_png: str | Path) -> None:
    rows = load_csv(bench_csv)
    if not rows:
        raise ValueError(f"Empty CSV file: {bench_csv}")
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[r["model"]].append(r)

    models = list(grouped.keys())
    metrics = [
        ("p2_mse", "Phase 2 Task Shift MSE (Lower Better)"),
        ("occ_mse", "Visual Occlusion MSE (Lower Better)"),
        ("closed_loop_drift", "Closed-Loop Rollout Drift (Lower Better)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    colors = [SLATE, AMBER, STEEL, NAVY]
    for ax, (key, title) in zip(axes, metrics):
        means = []
        for m in models:
            vals = [float(r[key]) for r in grouped[m] if r.get(key) not in (None, "", "nan")]
            finite_vals = [v for v in vals if np.isfinite(v)]
            means.append(float(np.mean(finite_vals)) if finite_vals else 0.0)
        bars = ax.bar(range(len(models)), means, color=colors[: len(models)], width=0.58)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.suptitle("4-Model Ablation Benchmark: Official V-JEPA 2-AC vs. Physical-Monism PIG-VJEPA2", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    print(f"[SAVED] Benchmark comparison chart saved to {out_png}")


def main():
    p = argparse.ArgumentParser(description="Visualize PIG-VJEPA2 training & benchmark results")
    p.add_argument("--train-csv", type=str, default=None)
    p.add_argument("--bench-csv", type=str, default=None)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    if args.train_csv:
        plot_training_dashboard(args.train_csv, args.out)
    elif args.bench_csv:
        plot_benchmark_bars(args.bench_csv, args.out)
    else:
        raise ValueError("Provide either --train-csv or --bench-csv")


if __name__ == "__main__":
    main()
