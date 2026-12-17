"""
Production Training Script for Physical-Monism PIG-VJEPA2 (built on Meta V-JEPA 2).

Features:
- Official-style YAML configuration (`configs/train/pig_jepa_ac.yaml`) + CLI overrides;
- Optional warm-start from official Meta V-JEPA 2 / V-JEPA 2-AC checkpoints;
- Cosine LR schedule + Cosine EMA momentum schedule (tau_start -> tau_end);
- Four-timescale decoupled optimizers (opt_phys & opt_value) + thermodynamic budget B(t)
  and dual-falsification engine (Phi_epistemic, Phi_viability -> U_epi, U_val);
- Structured CSV metric logging (`train_metrics.csv`) & periodic checkpoint save/resume.

Usage:
    python3 app/pig_jepa/train.py --config configs/train/pig_jepa_ac.yaml
    python3 app/pig_jepa/train.py --config configs/train/pig_jepa_ac.yaml --steps 200 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.pig_jepa.dataset import NPZTrajectoryDataset, SyntheticVideoPhysicsStream
from src.models.pig_jepa import PIGVJEPA2Config, PIGVJEPA2WorldModel, ThermodynamicConfig


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def cosine_schedule(step: int, total_steps: int, start_val: float, end_val: float) -> float:
    progress = min(1.0, max(0.0, step / max(1, total_steps - 1)))
    return end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * progress))


def build_config_from_yaml(raw: dict) -> tuple[PIGVJEPA2Config, ThermodynamicConfig]:
    d, m, o = raw["data"], raw["model"], raw["optimization"]
    model_cfg = PIGVJEPA2Config(
        img_size=tuple(d["img_size"]),
        patch_size=int(m["patch_size"]),
        num_frames=int(d["num_frames"]),
        tubelet_size=int(d["tubelet_size"]),
        embed_dim=int(m["embed_dim"]),
        encoder_depth=int(m["encoder_depth"]),
        encoder_num_heads=int(m["encoder_num_heads"]),
        predictor_embed_dim=int(m["predictor_embed_dim"]),
        predictor_depth=int(m["predictor_depth"]),
        predictor_num_heads=int(m["predictor_num_heads"]),
        action_embed_dim=int(d["action_embed_dim"]),
        ensemble_size=int(m["ensemble_size"]),
        num_slots=int(m["num_slots"]),
        slot_dim=int(m["slot_dim"]),
        inv_steps=int(m["inv_steps"]),
        use_fast_inversion=bool(m.get("use_fast_inversion", True)),
        use_pig_gating=bool(m.get("use_pig_gating", True)),
        dual_base_stopgrad_ablation=bool(m.get("dual_base_stopgrad_ablation", False)),
        ema_tau=float(o["ema_tau_start"]),
        gate_interval=int(o["gate_interval"]),
        phys_interval=int(o["phys_interval"]),
        meta_interval=int(o.get("meta_interval", 20)),
        lambda_energy=float(o["lambda_energy"]),
        lr_phys=float(o["lr_phys"]),
        lr_value=float(o["lr_value"]),
    )
    t_raw = raw.get("thermodynamic", {})
    thermo_cfg = ThermodynamicConfig(
        initial_budget=float(t_raw.get("initial_budget", 100.0)),
        warning_budget=float(t_raw.get("warning_budget", 35.0)),
        critical_budget=float(t_raw.get("critical_budget", 15.0)),
        cost_per_active_slot=float(t_raw.get("cost_per_active_slot", 0.08)),
        cost_per_shadow_slot=float(t_raw.get("cost_per_shadow_slot", 0.008)),
        cost_per_inv_step=float(t_raw.get("cost_per_inv_step", 0.05)),
        cost_action_coeff=float(t_raw.get("cost_action_coeff", 0.04)),
        cost_reconf_epi=float(t_raw.get("cost_reconf_epi", 4.0)),
        cost_reconf_val=float(t_raw.get("cost_reconf_val", 2.5)),
        epistemic_window=int(t_raw.get("epistemic_window", 16)),
        viability_window=int(t_raw.get("viability_window", 32)),
        epistemic_thresh=float(t_raw.get("epistemic_thresh", 0.55)),
        viability_thresh=float(t_raw.get("viability_thresh", 0.15)),
    )
    return model_cfg, thermo_cfg


def apply_planner_config(model: PIGVJEPA2WorldModel, raw: dict) -> None:
    p_raw = raw.get("planner", {})
    if not p_raw:
        return
    model.planner.num_samples = int(p_raw.get("num_samples", model.planner.num_samples))
    model.planner.num_elites = int(p_raw.get("num_elites", model.planner.num_elites))
    model.planner.num_iters = int(p_raw.get("num_iters", model.planner.num_iters))
    model.planner.action_min = float(p_raw.get("action_min", model.planner.action_min))
    model.planner.action_max = float(p_raw.get("action_max", model.planner.action_max))
    model.planner.beta_epistemic = float(p_raw.get("beta_epistemic", model.planner.beta_epistemic))
    model.planner.beta_energy = float(p_raw.get("beta_energy", model.planner.beta_energy))


def train(raw_cfg: dict, resume_ckpt: str | None = None) -> Path:
    meta = raw_cfg["meta"]
    data_cfg = raw_cfg["data"]
    opt_cfg = raw_cfg["optimization"]

    seed = int(meta["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = resolve_device(meta.get("device", "auto"))
    out_dir = Path(raw_cfg.get("folder", "./runs/pig_jepa_ac"))
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg, thermo_cfg = build_config_from_yaml(raw_cfg)
    model = PIGVJEPA2WorldModel(model_cfg, thermo_cfg=thermo_cfg).to(device)
    apply_planner_config(model, raw_cfg)

    # Optional warm-start from official Meta V-JEPA 2 / V-JEPA 2-AC weights
    if meta.get("official_encoder_ckpt") or meta.get("official_ac_predictor_ckpt"):
        model.load_official_vjepa2_weights(
            encoder_ckpt=meta.get("official_encoder_ckpt"),
            ac_predictor_ckpt=meta.get("official_ac_predictor_ckpt"),
        )
        print("[INFO] Loaded official Meta V-JEPA 2 warm-start weights.")

    opt_phys = torch.optim.AdamW(
        model.physical_parameters(),
        lr=model_cfg.lr_phys,
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
    )
    opt_value = torch.optim.AdamW(
        model.value_parameters(),
        lr=model_cfg.lr_value,
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
    )

    start_step = 0
    if resume_ckpt:
        payload = torch.load(resume_ckpt, map_location=device)
        model.load_state_dict(payload["model_state"])
        if "budget" in payload:
            model.budget_monitor.budget = float(payload["budget"])
        if payload.get("opt_phys"):
            opt_phys.load_state_dict(payload["opt_phys"])
        if payload.get("opt_value"):
            opt_value.load_state_dict(payload["opt_value"])
        start_step = int(payload.get("step", 0)) + 1
        print(f"[INFO] Resumed training from {resume_ckpt} at step {start_step}.")

    # Build data stream or NPZ DataLoader
    if data_cfg.get("mode", "synthetic") == "npz_trajectories":
        ds = NPZTrajectoryDataset(
            data_cfg["data_path"],
            num_frames=model_cfg.num_frames,
            tubelet_size=model_cfg.tubelet_size,
        )
        loader = torch.utils.data.DataLoader(
            ds, batch_size=int(data_cfg["batch_size"]), shuffle=True, drop_last=True
        )
        loader_iter = iter(loader)
        stream = None
    else:
        stream = SyntheticVideoPhysicsStream(
            batch_size=int(data_cfg["batch_size"]),
            img_size=model_cfg.img_size,
            num_frames=model_cfg.num_frames,
            tubelet_size=model_cfg.tubelet_size,
            action_dim=model_cfg.action_embed_dim,
            occlusion_prob=float(data_cfg.get("occlusion_prob", 0.20)),
            noisy_tv_strength=float(data_cfg.get("noisy_tv_strength", 1.0)),
            phase2_step=int(data_cfg.get("phase2_step", 60)),
            seed=seed,
            device=device,
        )
        loader = loader_iter = None

    total_steps = int(opt_cfg["total_steps"])
    log_freq = int(meta.get("log_freq", 10))
    ckpt_freq = int(meta.get("checkpoint_freq", 25))
    use_bf16 = bool(meta.get("use_bfloat16", False)) and device.type == "cuda"

    csv_path = out_dir / "train_metrics.csv"
    fieldnames = [
        "step", "phase", "occluded",
        "val_mse", "jepa_loss", "inv_res_norm", "vis_weight_eff",
        "joint_fisher_trace", "contraction_rho", "pred_epi_var",
        "sys_res_mag", "gamma_plast", "active_slots",
        "budget", "e_cost", "e_gain",
        "phi_epistemic", "phi_viability", "reconf_epi", "reconf_val",
        "ema_tau", "step_ms",
    ]
    append_csv = bool(resume_ckpt) and csv_path.exists()
    with open(csv_path, "a" if append_csv else "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        if not append_csv:
            writer.writeheader()

        model.train()
        for step in range(start_step, total_steps):
            t0 = time.perf_counter()

            # Cosine schedules for LR and EMA momentum
            ema_tau = cosine_schedule(
                step, total_steps, float(opt_cfg["ema_tau_start"]), float(opt_cfg["ema_tau_end"])
            )
            lr_p = cosine_schedule(step, total_steps, model_cfg.lr_phys, model_cfg.lr_phys * 0.1)
            lr_v = cosine_schedule(step, total_steps, model_cfg.lr_value, model_cfg.lr_value * 0.15)
            for pg in opt_phys.param_groups:
                pg["lr"] = lr_p
            for pg in opt_value.param_groups:
                pg["lr"] = lr_v

            if stream is not None:
                batch = stream.sample_batch(step)
                video = batch["video"]
                actions = batch["actions"]
                states = batch["states"]
                values = batch["values"]
                phase = int(batch["phase"])
                occluded = int(bool(batch["occluded"]))
            else:
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(loader)
                    batch = next(loader_iter)
                video = batch["video"].to(device)
                actions = batch["actions"].to(device)
                states = batch["states"].to(device)
                values = batch["values"].to(device)
                phase, occluded = 1, 0

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                metrics = model.step_online(
                    video, actions, states, values, opt_phys, opt_value, step, ema_tau=ema_tau
                )

            step_ms = (time.perf_counter() - t0) * 1000.0
            row = {
                "step": step,
                "phase": phase,
                "occluded": occluded,
                "ema_tau": round(ema_tau, 5),
                "step_ms": round(step_ms, 2),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            }
            writer.writerow(row)

            if step % log_freq == 0 or step == total_steps - 1:
                reconf_tag = ""
                if metrics["reconf_epi"] or metrics["reconf_val"]:
                    reconf_tag = f" [RECONF epi={metrics['reconf_epi']} val={metrics['reconf_val']}]"
                print(
                    f"[Step {step:04d}/{total_steps}] P{phase} occ={occluded} | "
                    f"val={metrics['val_mse']:.4f} jepa={metrics['jepa_loss']:.4f} "
                    f"rho={metrics['contraction_rho']:.3f} vis_w={metrics['vis_weight_eff']:.2f} "
                    f"gamma={metrics['gamma_plast']:.2f} slots={metrics['active_slots']}/{model_cfg.num_slots} "
                    f"B={metrics['budget']:.1f}{reconf_tag} ({step_ms:.1f} ms)"
                )

            if ckpt_freq > 0 and (step + 1) % ckpt_freq == 0:
                model.save_checkpoint(out_dir / f"ckpt_step_{step + 1:04d}.pt", step, opt_phys, opt_value)

    final_ckpt = out_dir / "ckpt_final.pt"
    model.save_checkpoint(final_ckpt, total_steps - 1, opt_phys, opt_value)
    print(f"[DONE] Final checkpoint saved to {final_ckpt}; metrics logged to {csv_path}")
    return final_ckpt


def parse_args():
    p = argparse.ArgumentParser(description="Train Physical-Monism PIG-VJEPA2 World Model")
    p.add_argument("--config", type=str, default="configs/train/pig_jepa_ac.yaml", help="YAML config path")
    p.add_argument("--folder", type=str, default=None, help="Override output folder")
    p.add_argument("--steps", type=int, default=None, help="Override total training steps")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    p.add_argument("--device", type=str, default=None, help="Override device (auto|cuda|cpu)")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.folder:
        cfg["folder"] = args.folder
    if args.steps is not None:
        cfg["optimization"]["total_steps"] = args.steps
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.device:
        cfg["meta"]["device"] = args.device
    train(cfg, resume_ckpt=args.resume)
