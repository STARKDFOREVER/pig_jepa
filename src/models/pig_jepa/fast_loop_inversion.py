"""
Fast-Loop Inference-as-Dynamics Block (tau_inv timescale).

Solves the multimodal joint inversion inverse problem (Monograph Ch. 7, Eq. 7.12 & Prop. 7.3):
    z_t* = argmin_z [ sum_m D_m(o_t^(m), g_m(z)) + D_dyn(z, z_prior; Sigma_dyn) ]
using:
  - Epistemic-uncertainty-aware dynamics prior precision Sigma_dyn^{-1} derived from
    EpistemicVisionTransformerPredictorAC;
  - Cauchy-Huber robust precision reweighting to attenuate occluded modalities;
  - Diagonal Gauss-Newton / Levenberg-Marquardt preconditioning estimating the Joint
    Fisher Information Matrix I_joint = I_dyn + sum_m I_m (Theorem 7.2) with batch-size-
    invariant per-sample energy scaling (fixing the 1/(B*T*K*d_s) vanishing-gradient bug);
  - Dynamic iteration throttling controlled by the Thermodynamic Budget Monitor B(t).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.pig_jepa.physical_slots import PhysicalSlotAdapter


class FastLoopDynamicsInversion(nn.Module):
    """Unrolled Levenberg-Marquardt / Gauss-Newton multimodal joint inversion block."""

    def __init__(
        self,
        inv_steps: int = 4,
        step_size: float = 0.45,
        lm_damping: float = 0.15,
        vis_precision: float = 1.0,
        state_precision: float = 1.4,
        dyn_precision: float = 1.0,
        robust_scale: float = 3.0,
    ):
        super().__init__()
        self.inv_steps = inv_steps
        self.step_size = step_size
        self.lm_damping = lm_damping
        self.vis_precision = vis_precision
        self.state_precision = state_precision
        self.dyn_precision = dyn_precision
        self.robust_scale = robust_scale

    def forward(
        self,
        slot_adapter: PhysicalSlotAdapter,
        z_init: torch.Tensor,
        z_prior: torch.Tensor,
        vis_obs: torch.Tensor,
        state_obs: torch.Tensor,
        pred_epi_var: Optional[torch.Tensor] = None,
        override_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            slot_adapter: PhysicalSlotAdapter providing factorized observation maps g_m(z).
            z_init: [B, T, K, d_s] amortized warm-start slots from encoder.
            z_prior: [B, T, K, d_s] dynamics prior slots predicted by Epistemic AC-Predictor.
            vis_obs: [B, T, embed_dim] pooled visual observation summary.
            state_obs: [B, T, state_dim] proprioceptive/tactile observation.
            pred_epi_var: Optional [B, T] or scalar epistemic variance modulating dynamics precision.
            override_steps: Optional compute-throttled step count from ThermodynamicBudgetMonitor.
        Returns:
            z_post: [B, T, K, d_s] refined posterior physical slots.
            info: dict with `residual_norm`, `vis_weight_eff`, `joint_fisher_trace`,
                  `contraction_rho`, and `inv_steps_used`.
        """
        steps = self.inv_steps if override_steps is None else max(1, int(override_steps))

        # Modulate dynamics prior precision inversely by predictor epistemic uncertainty
        if pred_epi_var is not None:
            epi_scale = float(pred_epi_var.detach().mean().item())
            eff_dyn_prec = self.dyn_precision / (1.0 + 2.0 * epi_scale)
        else:
            eff_dyn_prec = self.dyn_precision

        with torch.no_grad():
            vis_p, _ = slot_adapter.decode_modalities(z_prior)
            r_vis_prior = (vis_obs - vis_p).pow(2).mean(dim=-1, keepdim=True)
            alpha_prior = torch.clamp(r_vis_prior / (r_vis_prior + 0.5), 0.25, 0.90).unsqueeze(-1)
            z_start = alpha_prior * z_prior + (1.0 - alpha_prior) * z_init

        z = z_start.detach().clone().requires_grad_(True)
        req_grad_flags = [p.requires_grad for p in slot_adapter.parameters()]
        for p in slot_adapter.parameters():
            p.requires_grad_(False)

        vis_w_last = None
        fisher_trace_val = z.new_tensor(eff_dyn_prec)
        obs_fisher_val = z.new_tensor(0.0)
        z_prior_det = z_prior.detach()
        vis_obs_det = vis_obs.detach()
        state_obs_det = state_obs.detach()
        d_slot_total = max(1, z.shape[-2] * z.shape[-1])

        try:
            for _ in range(steps):
                vis_hat, state_hat = slot_adapter.decode_modalities(z)
                r_vis_sq = (vis_obs_det - vis_hat).pow(2).mean(dim=-1, keepdim=True)
                r_state_sq = (state_obs_det - state_hat).pow(2).mean(dim=-1, keepdim=True)

                # Cauchy robust precision reweighting (auto-attenuates occluded modalities)
                w_vis = self.vis_precision / (1.0 + self.robust_scale * r_vis_sq.detach())
                w_state = self.state_precision / (1.0 + self.robust_scale * r_state_sq.detach())
                vis_w_last = w_vis.squeeze(-1)

                # Sum over (B, T) so gradient wrt each element of z is batch-size invariant!
                e_obs_sum = (w_vis * r_vis_sq).sum() + (w_state * r_state_sq).sum()
                # Scale obs term by slot dimensionality so e_obs and e_dyn are O(1)-comparable
                grad_obs = torch.autograd.grad(e_obs_sum, z, retain_graph=False)[0] * float(d_slot_total)
                grad_dyn = eff_dyn_prec * (z.detach() - z_prior_det)
                grad_total = grad_obs + grad_dyn

                # Diagonal Gauss-Newton / Fisher curvature proxy: I_joint = I_dyn + I_obs
                i_obs_diag = grad_obs.pow(2)
                obs_fisher_val = i_obs_diag.mean().detach()
                h_diag = eff_dyn_prec + i_obs_diag + self.lm_damping
                fisher_trace_val = (eff_dyn_prec + i_obs_diag).mean().detach()

                delta_z = torch.clamp(grad_total / h_diag, -1.5, 1.5)
                z = (z.detach() - self.step_size * delta_z).requires_grad_(True)
        finally:
            for p, flag in zip(slot_adapter.parameters(), req_grad_flags):
                p.requires_grad_(flag)

        with torch.no_grad():
            vis_hat, state_hat = slot_adapter.decode_modalities(z)
            r_vis = (vis_obs_det - vis_hat).pow(2).mean(dim=-1)
            r_state = (state_obs_det - state_hat).pow(2).mean(dim=-1)
            residual_norm = torch.sqrt(r_vis + r_state + 1e-8)
            # Empirical contraction ratio rho = I_dyn / (I_dyn + I_obs) in (0, 1] (Theorem 7.3)
            contraction_rho = torch.clamp(eff_dyn_prec / (eff_dyn_prec + obs_fisher_val + 1e-6), 0.0, 1.0)

        return z.detach(), {
            "residual_norm": residual_norm,
            "vis_weight_eff": vis_w_last.detach(),
            "joint_fisher_trace": fisher_trace_val,
            "contraction_rho": contraction_rho,
            "inv_steps_used": z.new_tensor(float(steps)),
        }
