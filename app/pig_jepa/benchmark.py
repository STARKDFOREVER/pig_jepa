"""
Reproducible 4-Model Ablation Benchmark Suite for Physical-Monism PIG-VJEPA2.

Benchmarks 4 models head-to-head on identical video-physics streams & random seeds:
  1. Vanilla V-JEPA 2-AC      (Official VisionTransformer + VisionTransformerPredictorAC, no PIG, no inversion)
  2. Dual-Base StopGrad       (Ablation: splits physical base from task base via permanent stop-grad)
  3. PIG-VJEPA2 w/o Inversion (Ablation: PIG gating + surprise plasticity, no fast-loop inversion)
  4. Full PIG-VJEPA2          (Complete Physical-Monism PIG-JEPA + Fast-Loop Inversion + 4-Timescale)

Exports:
  - Markdown comparison table (`benchmark_summary.md`)
  - CSV raw results (`benchmark_results.csv`)
  - Multi-panel diagnostic plot (`benchmark_comparison.png`)

Usage:
    python3 app/pig_jepa/benchmark.py --steps 100 --seeds 42 43 --out-dir runs/benchmark
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.pig_jepa.dataset import SyntheticVideoPhysicsStream
from app.pig_jepa.visualize import plot_benchmark_bars
from src.models.pig_jepa import PIGVJEPA2Config, PIGVJEPA2WorldModel


def build_benchmark_variants(base_cfg: PIGVJEPA2Config) -> Dict[str, PIGVJEPA2Config]:
    return {
        "Vanilla_VJEPA2_AC": replace(
            base_cfg,
            use_fast_inversion=False,
            use_pig_gating=False,
            dual_base_stopgrad_ablation=True,
            ensemble_size=1,
        ),
        "DualBase_StopGrad": replace(
            base_cfg,
            use_fast_inversion=True,
            use_pig_gating=True,
            dual_base_stopgrad_ablation=True,
        ),
        "PIG_No_Inversion": replace(
            base_cfg,
            use_fast_inversion=False,
            use_pig_gating=True,
            dual_base_stopgrad_ablation=False,
        ),
        "Full_PIG_VJEPA2": replace(
            base_cfg,
            use_fast_inversion=True,
            use_pig_gating=True,
            dual_base_stopgrad_ablation=False,
        ),
    }


def run_single_trial(
    name: str,
    cfg: PIGVJEPA2Config,
    total_steps: int,
    phase2_step: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PIGVJEPA2WorldModel(cfg).to(device)
    opt_phys = torch.optim.AdamW(model.physical_parameters(), lr=cfg.lr_phys, weight_decay=1e-2)
    opt_val = torch.optim.AdamW(model.value_parameters(), lr=cfg.lr_value, weight_decay=1e-2)

    stream = SyntheticVideoPhysicsStream(
        batch_size=batch_size,
        img_size=cfg.img_size,
        num_frames=cfg.num_frames,
        tubelet_size=cfg.tubelet_size,
        action_dim=cfg.action_embed_dim,
        occlusion_prob=0.22,
        noisy_tv_strength=1.0,
        phase2_step=phase2_step,
        seed=seed,
        device=device,
    )

    p1_mses, p2_mses, occ_mses, rhos, latencies = [], [], [], [], []
    reconf_epi_total, reconf_val_total = 0, 0
    last_batch = None

    for step in range(total_steps):
        batch = stream.sample_batch(step)
        last_batch = batch
        t0 = time.perf_counter()
        m = model.step_online(
            batch["video"], batch["actions"], batch["states"], batch["values"],
            opt_phys, opt_val, step,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        rhos.append(m["contraction_rho"])
        reconf_epi_total += int(m["reconf_epi"])
        reconf_val_total += int(m["reconf_val"])

        if step >= max(10, phase2_step - 20) and step < phase2_step:
            p1_mses.append(m["val_mse"])
        if step >= max(phase2_step + 10, total_steps - 25):
            p2_mses.append(m["val_mse"])
        if batch["occluded"] and step >= 15:
            occ_mses.append(m["val_mse"])

    model.eval()
    rollout = model.rollout_comparison(
        last_batch["video"], last_batch["actions"], last_batch["states"], horizon_steps=4
    )
    _, mpc_info = model.plan_actions(last_batch["video"], last_batch["states"])
    param_m = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "model": name,
        "seed": seed,
        "p1_mse": float(np.mean(p1_mses)) if p1_mses else float("nan"),
        "p2_mse": float(np.mean(p2_mses)) if p2_mses else float("nan"),
        "occ_mse": float(np.mean(occ_mses)) if occ_mses else float("nan"),
        "open_loop_drift": rollout["open_loop_drift"],
        "closed_loop_drift": rollout["closed_loop_drift"],
        "contraction_ratio": rollout["contraction_ratio"],
        "contraction_rho": float(np.mean(rhos)) if rhos else 1.0,
        "mpc_plan_score": float(mpc_info["plan_best_score"]),
        "budget": float(model.budget_monitor.budget),
        "reconf_epi": reconf_epi_total,
        "reconf_val": reconf_val_total,
        "active_slots": float((model.gate.weights > model.gate.dormant_thresh).sum().item()),
        "step_ms": float(np.mean(latencies)),
        "params_M": round(param_m, 3),
    }


def main():
    p = argparse.ArgumentParser(description="Run 4-Model Reproducible Benchmark for PIG-VJEPA2")
    p.add_argument("--steps", type=int, default=80, help="Training steps per trial")
    p.add_argument("--phase2-step", type=int, default=40, help="Task phase-shift step")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size")
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds")
    p.add_argument("--device", type=str, default="auto", help="auto|cuda|cpu")
    p.add_argument("--out-dir", type=str, default="./runs/benchmark", help="Output directory")
    p.add_argument("--no-plot", action="store_true", help="Skip generating PNG comparison chart")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    ))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = PIGVJEPA2Config(
        img_size=(64, 64),
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=128,
        encoder_depth=2,
        encoder_num_heads=4,
        predictor_embed_dim=128,
        predictor_depth=2,
        predictor_num_heads=4,
        num_slots=6,
        slot_dim=32,
        inv_steps=3,
    )
    variants = build_benchmark_variants(base_cfg)

    all_rows: List[Dict[str, float]] = []
    for name, cfg in variants.items():
        for seed in args.seeds:
            print(f"[BENCH] Running {name} (seed={seed}, steps={args.steps}, device={device})...")
            res = run_single_trial(name, cfg, args.steps, args.phase2_step, args.batch_size, seed, device)
            all_rows.append(res)

    # Save raw CSV
    csv_path = out_dir / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Aggregate mean across seeds & emit Markdown table
    md_lines = [
        "# Physical-Monism PIG-VJEPA2 Benchmark Summary",
        "",
        "| Model | Phase 1 MSE | Phase 2 MSE | Occlusion MSE | Closed-Loop Drift | Inv rho | MPC Score | Budget B(T) | Active Slots | Step (ms) | Params (M) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in variants.keys():
        sub = [r for r in all_rows if r["model"] == name]
        md_lines.append(
            f"| {name} "
            f"| {np.mean([r['p1_mse'] for r in sub]):.4f} "
            f"| {np.mean([r['p2_mse'] for r in sub]):.4f} "
            f"| {np.mean([r['occ_mse'] for r in sub]):.4f} "
            f"| {np.mean([r['closed_loop_drift'] for r in sub]):.4f} "
            f"| {np.mean([r['contraction_rho'] for r in sub]):.3f} "
            f"| {np.mean([r['mpc_plan_score'] for r in sub]):.3f} "
            f"| {np.mean([r['budget'] for r in sub]):.1f} "
            f"| {np.mean([r['active_slots'] for r in sub]):.1f}/{base_cfg.num_slots} "
            f"| {np.mean([r['step_ms'] for r in sub]):.1f} "
            f"| {sub[0]['params_M']:.3f} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = out_dir / "benchmark_summary.md"
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)

    if not args.no_plot:
        plot_benchmark_bars(csv_path, out_dir / "benchmark_comparison.png")

    print(f"[DONE] Saved CSV to {csv_path} and Markdown report to {md_path}")


if __name__ == "__main__":
    main()
