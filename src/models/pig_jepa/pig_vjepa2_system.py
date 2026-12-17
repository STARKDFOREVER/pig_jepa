"""
End-to-End Physical-Monism PIG-VJEPA2 World Model integrating Meta's official
`VisionTransformer` + `EpistemicVisionTransformerPredictorAC` with all 4 timescales:
  1. tau_inv  : Levenberg-Marquardt Fast-Loop Dynamics-as-Fusion Inversion (with Fisher trace & rho)
  2. tau_gate : Dual-Signal PIG Local Metric Gating + Distributional Ensemble Value Head
  3. tau_phys : Official V-JEPA 2-AC Latent Prediction + Surprise-Gated Plasticity gamma_plast(t)
  4. tau_meta : Thermodynamic Budget Monitor B(t) + Dual-Falsification (Phi_epi, Phi_viab -> U_epi, U_val)
Plus closed-loop risk-aware latent CEM/MPC planning (`plan_actions`).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vision_transformer import VisionTransformer
from src.models.pig_jepa.epistemic_ac_predictor import EpistemicVisionTransformerPredictorAC
from src.models.pig_jepa.fast_loop_inversion import FastLoopDynamicsInversion
from src.models.pig_jepa.mpc_planner import PIGLatentMPCPlanner
from src.models.pig_jepa.physical_slots import PhysicalSlotAdapter
from src.models.pig_jepa.pig_gate_and_plasticity import (
    DistributionalValueHead,
    DualSignalPIGGate,
    SurpriseGatedPlasticityController,
)
from src.models.pig_jepa.thermodynamic_meta import (
    DualFalsificationEngine,
    ThermodynamicBudgetMonitor,
    ThermodynamicConfig,
)


@dataclass
class PIGVJEPA2Config:
    img_size: Tuple[int, int] = (64, 64)
    patch_size: int = 16
    num_frames: int = 4
    tubelet_size: int = 2
    embed_dim: int = 128
    encoder_depth: int = 2
    encoder_num_heads: int = 4
    predictor_embed_dim: int = 128
    predictor_depth: int = 2
    predictor_num_heads: int = 4
    action_embed_dim: int = 7
    ensemble_size: int = 4
    num_slots: int = 6
    slot_dim: int = 32
    inv_steps: int = 3
    use_fast_inversion: bool = True
    use_pig_gating: bool = True
    dual_base_stopgrad_ablation: bool = False
    ema_tau: float = 0.96
    gate_interval: int = 2
    phys_interval: int = 4
    meta_interval: int = 20
    lambda_energy: float = 0.10
    lr_phys: float = 1e-3
    lr_value: float = 3e-3


class PIGVJEPA2WorldModel(nn.Module):
    """Complete Physical-Monism Four-Timescale Upgrade to Meta's Official V-JEPA 2-AC."""

    def __init__(self, cfg: PIGVJEPA2Config, thermo_cfg: Optional[ThermodynamicConfig] = None):
        super().__init__()
        if cfg.num_frames % cfg.tubelet_size != 0:
            raise ValueError(
                f"num_frames ({cfg.num_frames}) must be divisible by tubelet_size ({cfg.tubelet_size})"
            )
        self.cfg = cfg
        self.thermo_cfg = thermo_cfg or ThermodynamicConfig()

        # 1. Official V-JEPA 2 Context Encoder & EMA Target Encoder
        self.encoder = VisionTransformer(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            num_frames=cfg.num_frames,
            tubelet_size=cfg.tubelet_size,
            embed_dim=cfg.embed_dim,
            depth=cfg.encoder_depth,
            num_heads=cfg.encoder_num_heads,
            use_rope=True,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # 2. Epistemic-Aware Action-Conditioned Predictor (subclasses official V-JEPA 2-AC)
        self.predictor = EpistemicVisionTransformerPredictorAC(
            img_size=cfg.img_size,
            patch_size=cfg.patch_size,
            num_frames=cfg.num_frames,
            tubelet_size=cfg.tubelet_size,
            embed_dim=cfg.embed_dim,
            predictor_embed_dim=cfg.predictor_embed_dim,
            depth=cfg.predictor_depth,
            num_heads=cfg.predictor_num_heads,
            action_embed_dim=cfg.action_embed_dim,
            ensemble_size=cfg.ensemble_size,
            use_rope=True,
            is_frame_causal=True,
        )

        # 3. Unified Physical Manifold Slot Adapter & Fast-Loop Gauss-Newton Inversion
        self.slot_adapter = PhysicalSlotAdapter(
            embed_dim=cfg.embed_dim,
            state_dim=cfg.action_embed_dim,
            num_slots=cfg.num_slots,
            slot_dim=cfg.slot_dim,
        )
        self.fast_inversion = FastLoopDynamicsInversion(inv_steps=cfg.inv_steps)

        # 4. Dual-Signal PIG Gate, Distributional Value Head & Latent MPC Planner
        self.gate = DualSignalPIGGate(num_slots=cfg.num_slots, lambda_energy=cfg.lambda_energy)
        self.value_head = DistributionalValueHead(
            num_slots=cfg.num_slots,
            slot_dim=cfg.slot_dim,
            ensemble_size=cfg.ensemble_size,
        )
        self.planner = PIGLatentMPCPlanner(action_dim=cfg.action_embed_dim)

        # 5. Four-Timescale Controller + Thermodynamic Survival Budget + Dual Falsification Engine
        self.controller = SurpriseGatedPlasticityController(
            gate_interval=cfg.gate_interval,
            phys_interval=cfg.phys_interval,
            meta_interval=cfg.meta_interval,
        )
        self.budget_monitor = ThermodynamicBudgetMonitor(self.thermo_cfg)
        self.falsification = DualFalsificationEngine(self.thermo_cfg)

    @torch.no_grad()
    def update_ema_target(self, tau: Optional[float] = None) -> None:
        m = self.cfg.ema_tau if tau is None else tau
        for p_t, p in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.data.mul_(m).add_(p.data, alpha=1.0 - m)

    def load_official_vjepa2_weights(
        self,
        encoder_ckpt: Optional[str] = None,
        ac_predictor_ckpt: Optional[str] = None,
    ) -> None:
        if encoder_ckpt:
            sd = torch.load(encoder_ckpt, map_location="cpu")
            sd = sd.get("encoder", sd.get("target_encoder", sd))
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
            self.encoder.load_state_dict(sd, strict=False)
            self.target_encoder.load_state_dict(self.encoder.state_dict())
        if ac_predictor_ckpt:
            sd = torch.load(ac_predictor_ckpt, map_location="cpu")
            sd = sd.get("predictor", sd)
            self.predictor.load_from_official_ac_predictor(sd)

    def save_checkpoint(
        self,
        path: str | Path,
        step: int,
        opt_phys: Optional[torch.optim.Optimizer] = None,
        opt_value: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": step,
            "config": asdict(self.cfg),
            "thermo_config": asdict(self.thermo_cfg),
            "model_state": self.state_dict(),
            "budget": self.budget_monitor.budget,
            "opt_phys": opt_phys.state_dict() if opt_phys is not None else None,
            "opt_value": opt_value.state_dict() if opt_value is not None else None,
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> Tuple["PIGVJEPA2WorldModel", int]:
        payload = torch.load(path, map_location=device)
        cfg_dict = dict(payload["config"])
        cfg_dict["img_size"] = tuple(cfg_dict["img_size"])
        t_cfg = ThermodynamicConfig(**payload["thermo_config"]) if "thermo_config" in payload else None
        model = cls(PIGVJEPA2Config(**cfg_dict), thermo_cfg=t_cfg).to(device)
        model.load_state_dict(payload["model_state"])
        if "budget" in payload:
            model.budget_monitor.budget = float(payload["budget"])
        return model, int(payload.get("step", 0))

    def physical_parameters(self):
        return (
            list(self.encoder.parameters())
            + list(self.predictor.parameters())
            + list(self.slot_adapter.parameters())
        )

    def value_parameters(self):
        return list(self.value_head.parameters())

    def plan_actions(
        self,
        video_clip: torch.Tensor,
        states: torch.Tensor,
        goal_slots: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.planner.plan(self, video_clip, states, goal_slots=goal_slots)

    @torch.no_grad()
    def rollout_comparison(
        self,
        video_clip: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        horizon_steps: int = 3,
    ) -> Dict[str, float]:
        """
        Fair multi-step rollout comparison:
        - Open-loop rolls `tokens_ol` forward autoregressively with NO inversion anchoring.
        - Closed-loop ALSO rolls `tokens_cl` forward autoregressively, applying
          `FastLoopDynamicsInversion` to anchor the latent slot trajectory against
          multimodal observation residuals at each step.
        """
        T_tok = self.cfg.num_frames // self.cfg.tubelet_size
        tokens_gt = self.encoder(video_clip)
        z_gt, vis_obs = self.slot_adapter(tokens_gt, states, T_tok)

        tokens_ol = tokens_gt.clone()
        for _ in range(horizon_steps):
            tokens_ol, _, _, _ = self.predictor.forward_epistemic(tokens_ol, actions, states)
        z_ol, _ = self.slot_adapter(tokens_ol, states, T_tok)
        open_loop_drift = float(F.mse_loss(z_ol, z_gt).item())

        tokens_cl = tokens_gt.clone()
        z_cl = z_gt.clone()
        for _ in range(horizon_steps):
            tokens_cl, epi_var, _, _ = self.predictor.forward_epistemic(tokens_cl, actions, states)
            z_prior, _ = self.slot_adapter(tokens_cl, states, T_tok)
            with torch.enable_grad():
                z_cl, _ = self.fast_inversion(
                    self.slot_adapter, z_cl, z_prior, vis_obs, states, pred_epi_var=epi_var
                )
        closed_loop_drift = float(F.mse_loss(z_cl, z_gt).item())

        return {
            "open_loop_drift": open_loop_drift,
            "closed_loop_drift": closed_loop_drift,
            "contraction_ratio": closed_loop_drift / (open_loop_drift + 1e-8),
        }

    @torch.no_grad()
    def compute_energy_landscape(
        self,
        video_clip: torch.Tensor,
        candidate_actions: torch.Tensor,
        states: torch.Tensor,
        goal_slots: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T_tok = self.cfg.num_frames // self.cfg.tubelet_size
        tokens = self.encoder(video_clip)
        w = self.gate.weights.view(1, 1, self.cfg.num_slots, 1)
        energies, risks = [], []
        for c in range(candidate_actions.shape[0]):
            pred_tok, epi_var, _, _ = self.predictor.forward_epistemic(tokens, candidate_actions[c], states)
            z_pred, _ = self.slot_adapter(pred_tok, states, T_tok)
            dist = ((z_pred - goal_slots) * w).pow(2).mean(dim=(1, 2, 3))
            risk = epi_var.mean(dim=(1, 2))
            energies.append(dist + self.planner.beta_epistemic * risk)
            risks.append(risk)
        return torch.stack(energies, dim=0), torch.stack(risks, dim=0)

    def step_online(
        self,
        video_clip: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        target_values: torch.Tensor,
        opt_phys: torch.optim.Optimizer,
        opt_value: torch.optim.Optimizer,
        step: int,
        ema_tau: Optional[float] = None,
    ) -> Dict[str, float]:
        cfg = self.cfg
        T_tok = cfg.num_frames // cfg.tubelet_size

        # ---------- 1. Fast Timescale (tau_inv): Epistemic Prior + Gauss-Newton Inversion ----------
        with torch.no_grad():
            tokens_enc = self.encoder(video_clip)
            pred_mean_tokens, pred_epi_var, _, _ = self.predictor.forward_epistemic(
                tokens_enc, actions, states
            )
            z_init, vis_obs = self.slot_adapter(tokens_enc, states, T_tok)
            z_prior, _ = self.slot_adapter(pred_mean_tokens, states, T_tok)

        throttled_steps = self.budget_monitor.recommended_inv_steps(cfg.inv_steps)
        if cfg.use_fast_inversion:
            z_post, inv_info = self.fast_inversion(
                self.slot_adapter,
                z_init,
                z_prior,
                vis_obs,
                states,
                pred_epi_var=pred_epi_var,
                override_steps=throttled_steps,
            )
            inv_res_norm = float(inv_info["residual_norm"].mean().item())
            vis_w_eff = float(inv_info["vis_weight_eff"].mean().item())
            fisher_trace = float(inv_info["joint_fisher_trace"].item())
            contraction_rho = float(inv_info["contraction_rho"].item())
            inv_steps_used = int(inv_info["inv_steps_used"].item())
        else:
            z_post = z_init
            inv_res_norm = float((z_init - z_prior).pow(2).mean().sqrt().item())
            vis_w_eff = 1.0
            fisher_trace = 1.0
            contraction_rho = 1.0
            inv_steps_used = 0

        # ---------- 2. Medium Timescale: Local Metric Projection & Distributional Value Update ----------
        w = self.gate.weights.view(1, 1, cfg.num_slots, 1) if cfg.use_pig_gating else torch.ones(
            1, 1, cfg.num_slots, 1, device=video_clip.device
        )
        w_var = w.clone().detach().requires_grad_(True)
        z_masked = z_post.detach() * w_var

        q_mean, q_epi_var, q_ale_var, q_preds = self.value_head(z_masked)
        val_err = target_values - q_mean
        loss_val_nll = (0.5 * (val_err.pow(2) / q_ale_var + torch.log(q_ale_var))).mean()
        loss_val_ens = sum(F.mse_loss(q_preds[e], target_values) for e in range(cfg.ensemble_size)) / cfg.ensemble_size
        loss_value = 0.25 * loss_val_nll + loss_val_ens

        opt_value.zero_grad()
        loss_value.backward()
        beneficial_grad_sens = (-w_var.grad).view(cfg.num_slots).detach()
        opt_value.step()

        with torch.no_grad():
            sys_res = self.value_head.purify_systematic_residual(target_values, q_mean, q_ale_var)
            sys_res_mag = float(sys_res.abs().mean().item())

        # ---------- 3. Medium Timescale (tau_gate): Dual-Signal PIG Metric Gate Update ----------
        if cfg.use_pig_gating and self.controller.should_update_gate(step):
            self.gate.step_gate(z_post, beneficial_grad_sens, sys_res, step)

        # ---------- 4. Slow Timescale (tau_phys): Official V-JEPA 2-AC + Surprise-Gated Plasticity ----------
        jepa_loss_val = 0.0
        gamma_plast = 0.0
        if self.controller.should_update_physics(step):
            tokens_ctx = self.encoder(video_clip)
            with torch.no_grad():
                tokens_tgt = self.target_encoder(video_clip)
                tokens_tgt = F.layer_norm(tokens_tgt, (tokens_tgt.size(-1),))

            _, _, _, head_preds = self.predictor.forward_epistemic(tokens_ctx, actions, states)
            P = tokens_ctx.shape[1] // T_tok
            if T_tok > 1:
                tgt_next = tokens_tgt.view(-1, T_tok, P, cfg.embed_dim)[:, 1:]
                loss_jepa = sum(
                    F.smooth_l1_loss(
                        head_preds[e].view(-1, T_tok, P, cfg.embed_dim)[:, :-1], tgt_next
                    )
                    for e in range(cfg.ensemble_size)
                ) / cfg.ensemble_size
            else:
                loss_jepa = sum(
                    F.smooth_l1_loss(head_preds[e], tokens_tgt) for e in range(cfg.ensemble_size)
                ) / cfg.ensemble_size

            slots_live, vis_summary_live = self.slot_adapter(tokens_ctx, states, T_tok)
            vis_rec, state_rec = self.slot_adapter.decode_modalities(slots_live)
            loss_gen = F.mse_loss(vis_rec, vis_summary_live.detach()) + F.mse_loss(state_rec, states)
            loss_decorr = self.slot_adapter.cross_slot_decorrelation_loss(slots_live)

            if cfg.dual_base_stopgrad_ablation:
                gamma_plast = 0.0
                loss_task_probe = loss_jepa.new_tensor(0.0)
            else:
                max_pig = float(self.gate.pig_ema.max().item()) if cfg.use_pig_gating else 0.0
                gamma_plast = self.controller.compute_gamma_plast(sys_res_mag, max_pig)
                q_probe, _, _, _ = self.value_head(slots_live * w.detach())
                loss_task_probe = F.mse_loss(q_probe, target_values)

            loss_phys = (
                loss_jepa
                + 0.4 * loss_gen
                + 0.1 * loss_decorr
                + 0.3 * gamma_plast * loss_task_probe
            )

            opt_phys.zero_grad()
            loss_phys.backward()
            torch.nn.utils.clip_grad_norm_(self.physical_parameters(), 5.0)
            opt_phys.step()
            self.update_ema_target(tau=ema_tau)
            jepa_loss_val = float(loss_jepa.item())

        # ---------- 5. Ultra-Slow Timescale (tau_meta): Thermodynamic Budget & Dual Falsification ----------
        active_slots = int((self.gate.weights > self.gate.dormant_thresh).sum().item())
        dormant_slots = cfg.num_slots - active_slots
        act_norm_sq = float(actions.pow(2).mean().item())
        val_mse = float(F.mse_loss(q_mean, target_values).item())
        e_gain = float(max(0.05, 0.95 / (1.0 + val_mse)))

        reconf_epi, reconf_val = False, False
        phi_epi, phi_viab = -1.0, -1.0

        base_cost = self.budget_monitor.compute_step_cost(
            active_slots, dormant_slots, inv_steps_used, act_norm_sq
        )
        self.falsification.record(
            uneliminable_residual=inv_res_norm,
            e_cost=base_cost,
            e_gain=e_gain,
            proxy_value=float(q_mean.mean().item()),
        )

        if self.controller.should_check_meta_falsification(step):
            phi_epi, phi_viab, trig_epi, trig_viab = self.falsification.evaluate()
            if trig_epi and self.budget_monitor.can_afford_reconfiguration(self.thermo_cfg.cost_reconf_epi):
                target_slot = int(torch.argmin(self.gate.weights).item())
                self.slot_adapter.reconfigure_slot(target_slot)
                self.gate.weights[target_slot] = 0.35
                self.gate.reset_slot_stats(target_slot)
                self.falsification.epi_reconf_count += 1
                reconf_epi = True
            if trig_viab and self.budget_monitor.can_afford_reconfiguration(self.thermo_cfg.cost_reconf_val):
                self.gate.lambda_energy = min(0.50, self.gate.lambda_energy * 1.15)
                self.planner.beta_epistemic = min(1.0, self.planner.beta_epistemic * 1.15)
                self.falsification.val_reconf_count += 1
                reconf_val = True

        total_step_cost = self.budget_monitor.compute_step_cost(
            active_slots, dormant_slots, inv_steps_used, act_norm_sq, reconf_epi, reconf_val
        )
        thermo_stats = self.budget_monitor.update(total_step_cost, e_gain)

        return {
            "val_mse": val_mse,
            "jepa_loss": jepa_loss_val,
            "inv_res_norm": inv_res_norm,
            "vis_weight_eff": vis_w_eff,
            "joint_fisher_trace": fisher_trace,
            "contraction_rho": contraction_rho,
            "pred_epi_var": float(pred_epi_var.mean().item()),
            "sys_res_mag": sys_res_mag,
            "gamma_plast": gamma_plast,
            "active_slots": active_slots,
            "budget": thermo_stats["budget"],
            "e_cost": thermo_stats["e_cost"],
            "e_gain": thermo_stats["e_gain"],
            "phi_epistemic": phi_epi,
            "phi_viability": phi_viab,
            "reconf_epi": int(reconf_epi),
            "reconf_val": int(reconf_val),
        }
