"""
Evaluation & Diagnostic Test Script for Physical-Monism PIG-VJEPA2.

Loads a trained checkpoint and runs 6 structured evaluation protocols:
1. Clean Phase 1 & Phase 2 Value Prediction MSE;
2. Visual Occlusion Stress Test (Cauchy visual precision decay, Fisher trace, contraction rho, MSE);
3. Open-Loop vs. Residual-Anchored Closed-Loop Multi-Step Rollout Drift (Ch. 5 & Thm. 7.3);
4. Robot Planning Energy Landscape Discrimination Margin (V-JEPA 2-AC planning API);
5. Risk-Aware Latent CEM/MPC Planning Score & Epistemic Risk (`model.plan_actions`);
6. Gate Sparsity, Active Slot Ratio, Epistemic Uncertainty Calibration & Thermodynamic Budget B(t).

Usage:
    python3 app/pig_jepa/eval.py --ckpt runs/pig_jepa_ac/ckpt_final.pt --out runs/pig_jepa_ac/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.pig_jepa.dataset import SyntheticVideoPhysicsStream
from src.models.pig_jepa import PIGVJEPA2WorldModel


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str | Path,
    num_eval_batches: int = 12,
    batch_size: int = 8,
    rollout_horizon: int = 4,
    device_str: str = "auto",
    seed: int = 123,
) -> Dict[str, float]:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (
        "cpu" if device_str == "auto" else device_str
    ))
    model, trained_step = PIGVJEPA2WorldModel.load_checkpoint(ckpt_path, device=device)
    model.eval()
    cfg = model.cfg
    T_tok = cfg.num_frames // cfg.tubelet_size

    stream = SyntheticVideoPhysicsStream(
        batch_size=batch_size,
        img_size=cfg.img_size,
        num_frames=cfg.num_frames,
        tubelet_size=cfg.tubelet_size,
        action_dim=cfg.action_embed_dim,
        seed=seed,
        device=device,
    )

    p1_mses, p2_mses, occ_mses = [], [], []
    clean_vis_w, occ_vis_w = [], []
    fisher_traces, inv_rhos = [], []
    ol_drifts, cl_drifts = [], []
    epi_vars, plan_margins = [], []
    mpc_scores, mpc_risks = [], []

    w = model.gate.weights.view(1, 1, cfg.num_slots, 1)

    for b_idx in range(num_eval_batches):
        for phase, bucket in [(1, p1_mses), (2, p2_mses)]:
            batch = stream.sample_batch(b_idx, force_occlusion=False, force_phase=phase)
            tokens = model.encoder(batch["video"])
            pred_tok, epi_v, _, _ = model.predictor.forward_epistemic(tokens, batch["actions"], batch["states"])
            z_init, vis_obs = model.slot_adapter(tokens, batch["states"], T_tok)
            z_prior, _ = model.slot_adapter(pred_tok, batch["states"], T_tok)
            with torch.enable_grad():
                z_post, inv_info = model.fast_inversion(
                    model.slot_adapter, z_init, z_prior, vis_obs, batch["states"], pred_epi_var=epi_v
                )
            q_mean, _, _, _ = model.value_head(z_post * w)
            bucket.append(float(F.mse_loss(q_mean, batch["values"]).item()))
            if phase == 2:
                clean_vis_w.append(float(inv_info["vis_weight_eff"].mean().item()))
                fisher_traces.append(float(inv_info["joint_fisher_trace"].item()))
                inv_rhos.append(float(inv_info["contraction_rho"].item()))
                epi_vars.append(float(epi_v.mean().item()))

        # Visual Occlusion Stress Test
        occ_batch = stream.sample_batch(b_idx, force_occlusion=True, force_phase=2)
        tokens_o = model.encoder(occ_batch["video"])
        pred_o, epi_vo, _, _ = model.predictor.forward_epistemic(tokens_o, occ_batch["actions"], occ_batch["states"])
        z_init_o, vis_obs_o = model.slot_adapter(tokens_o, occ_batch["states"], T_tok)
        z_prior_o, _ = model.slot_adapter(pred_o, occ_batch["states"], T_tok)
        with torch.enable_grad():
            z_post_o, inv_info_o = model.fast_inversion(
                model.slot_adapter, z_init_o, z_prior_o, vis_obs_o, occ_batch["states"], pred_epi_var=epi_vo
            )
        q_occ, _, _, _ = model.value_head(z_post_o * w)
        occ_mses.append(float(F.mse_loss(q_occ, occ_batch["values"]).item()))
        occ_vis_w.append(float(inv_info_o["vis_weight_eff"].mean().item()))

        # Multi-step Open-Loop vs. Closed-Loop Rollout Contraction
        rollout_stats = model.rollout_comparison(
            batch["video"], batch["actions"], batch["states"], horizon_steps=rollout_horizon
        )
        ol_drifts.append(rollout_stats["open_loop_drift"])
        cl_drifts.append(rollout_stats["closed_loop_drift"])

        # Energy-Landscape Action Discrimination Margin (V-JEPA 2-AC planning check)
        cand_actions = torch.stack(
            [batch["actions"], -batch["actions"], torch.randn_like(batch["actions"])], dim=0
        )
        energies, _ = model.compute_energy_landscape(batch["video"], cand_actions, batch["states"], z_post)
        plan_margins.append(float((energies.max(dim=0).values - energies.min(dim=0).values).mean().item()))

        # Risk-Aware Latent CEM/MPC Planning Check (on first 3 batches to keep eval snappy)
        if b_idx < 3:
            _, mpc_info = model.plan_actions(batch["video"], batch["states"], goal_slots=z_post)
            mpc_scores.append(mpc_info["plan_best_score"])
            mpc_risks.append(mpc_info["plan_mean_epi_risk"])

    report = {
        "checkpoint": str(ckpt_path),
        "trained_step": trained_step,
        "phase1_clean_mse": float(np.mean(p1_mses)),
        "phase2_clean_mse": float(np.mean(p2_mses)),
        "phase2_occlusion_mse": float(np.mean(occ_mses)),
        "clean_vis_precision_weight": float(np.mean(clean_vis_w)),
        "occluded_vis_precision_weight": float(np.mean(occ_vis_w)),
        "mean_joint_fisher_trace": float(np.mean(fisher_traces)),
        "mean_inversion_contraction_rho": float(np.mean(inv_rhos)),
        "open_loop_rollout_drift": float(np.mean(ol_drifts)),
        "closed_loop_rollout_drift": float(np.mean(cl_drifts)),
        "rollout_contraction_ratio": float(np.mean(cl_drifts) / (np.mean(ol_drifts) + 1e-8)),
        "mean_epistemic_var": float(np.mean(epi_vars)),
        "planning_energy_margin": float(np.mean(plan_margins)),
        "mpc_plan_best_score": float(np.mean(mpc_scores)) if mpc_scores else 0.0,
        "mpc_plan_mean_epi_risk": float(np.mean(mpc_risks)) if mpc_risks else 0.0,
        "thermodynamic_budget": float(model.budget_monitor.budget),
        "active_slots": int((model.gate.weights > model.gate.dormant_thresh).sum().item()),
        "total_slots": int(cfg.num_slots),
        "gate_weights": [round(float(x), 4) for x in model.gate.weights.tolist()],
    }
    return report


def main():
    p = argparse.ArgumentParser(description="Evaluate Trained Physical-Monism PIG-VJEPA2 Checkpoint")
    p.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint .pt")
    p.add_argument("--batches", type=int, default=12, help="Number of evaluation batches")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size")
    p.add_argument("--horizon", type=int, default=4, help="Multi-step rollout horizon")
    p.add_argument("--device", type=str, default="auto", help="auto|cuda|cpu")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output report path")
    args = p.parse_args()

    report = evaluate_checkpoint(
        args.ckpt,
        num_eval_batches=args.batches,
        batch_size=args.batch_size,
        rollout_horizon=args.horizon,
        device_str=args.device,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVED] Evaluation report written to {out_p}")


if __name__ == "__main__":
    main()
