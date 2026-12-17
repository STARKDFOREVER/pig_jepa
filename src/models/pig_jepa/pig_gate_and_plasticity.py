"""
Dual-Signal Pragmatic Information Gain (PIG) Gating, Distributional Value Head,
and Surprise-Gated Plasticity Controller (Monograph Ch. 7, Sec. 7.6).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistributionalValueHead(nn.Module):
    """
    Ensemble distributional value head operating directly on the local metric-projected
    physical manifold Pi_tau(z; w_tau) = w_tau * z (NO separate task base).
    Explicitly separates epistemic variance (ensemble disagreement) and aleatoric
    variance (heteroscedastic head) to purify the systematic residual delta_V_sys.
    """

    def __init__(self, num_slots: int, slot_dim: int, ensemble_size: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.ensemble_size = ensemble_size
        in_dim = num_slots * slot_dim

        self.value_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(ensemble_size)
        ])
        self.aleatoric_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self, z_masked: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_masked: [B, T, K, d_s] metric-projected physical slots.
        Returns:
            q_mean: [B, T, 1], q_epi_var: [B, T, 1], q_ale_var: [B, T, 1], q_preds: [E, B, T, 1]
        """
        B, T, K, d_s = z_masked.shape
        flat = z_masked.reshape(B * T, K * d_s)
        q_preds = torch.stack([h(flat) for h in self.value_heads], dim=0).view(self.ensemble_size, B, T, 1)
        q_mean = q_preds.mean(dim=0)
        q_epi_var = q_preds.var(dim=0, unbiased=False)
        q_ale_var = F.softplus(self.aleatoric_head(flat)).view(B, T, 1) + 1e-3
        return q_mean, q_epi_var, q_ale_var, q_preds

    @staticmethod
    def purify_systematic_residual(
        target_value: torch.Tensor,
        q_mean: torch.Tensor,
        q_ale_var: torch.Tensor,
        aleatoric_margin: float = 0.15,
    ) -> torch.Tensor:
        """Removes irreducible aleatoric noise floor to isolate systematic epistemic residual."""
        raw_res = target_value - q_mean
        ale_std = torch.sqrt(q_ale_var.clamp_min(1e-6))
        return torch.sign(raw_res) * F.relu(raw_res.abs() - aleatoric_margin * ale_std)


class DualSignalPIGGate(nn.Module):
    """
    Dual-Signal Adaptive Local Metric Gate w_tau in [0, 1]^K:
      - Active slots (w_j > dormant_thresh): gradient pruning via beneficial value sensitivity
        s_j = -dL_val / dw_j minus thermodynamic cost lambda_E * c_j.
      - Dormant slots (w_j <= dormant_thresh): gradient-free recruitment via low-power Shadow
        Probe Pool computing finite-sample unbiased Adjusted-R^2 PIG surrogate on
        standardized polynomial features (scale-invariant against high-variance Noisy-TV).
    """

    def __init__(
        self,
        num_slots: int,
        slot_costs: Optional[torch.Tensor] = None,
        dormant_thresh: float = 0.08,
        shadow_stride: int = 2,
        lambda_energy: float = 0.12,
        lr_prune: float = 0.25,
        lr_recruit: float = 0.70,
        ema_decay: float = 0.65,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.dormant_thresh = dormant_thresh
        self.shadow_stride = shadow_stride
        self.lambda_energy = lambda_energy
        self.lr_prune = lr_prune
        self.lr_recruit = lr_recruit
        self.ema_decay = ema_decay

        self.register_buffer("weights", torch.ones(num_slots))
        costs = slot_costs if slot_costs is not None else torch.ones(num_slots)
        self.register_buffer("slot_costs", costs.float())
        self.register_buffer("pig_ema", torch.zeros(num_slots))
        self.register_buffer("sens_ema", torch.zeros(num_slots))

    @torch.no_grad()
    def reset_slot_stats(self, slot_idx: int) -> None:
        """Clears stale sensitivity & PIG history when U_epi reconfigures a slot."""
        self.pig_ema[slot_idx] = 0.0
        self.sens_ema[slot_idx] = 0.0

    @torch.no_grad()
    def compute_pig_surrogate(self, slots: torch.Tensor, sys_residual: torch.Tensor) -> torch.Tensor:
        """
        Computes finite-sample unbiased Adjusted-R^2 epistemic variance reduction per slot
        using column-standardized linear + quadratic basis (prevents high-variance Noisy-TV
        scale bias in ridge regression).
        """
        B, T, K, d_s = slots.shape
        N = B * T
        r = sys_residual.reshape(N)
        r_c = r - r.mean()
        r_var = r_c.pow(2).mean()
        if r_var.item() < 1e-6 or N <= 4:
            return slots.new_zeros(K)

        pig_scores = slots.new_zeros(K)
        for j in range(K):
            zj = slots[:, :, j, :].reshape(N, d_s)
            if d_s > 8:
                # Select top coordinates by correlation magnitude with residual (instead of raw variance)
                zj_c = zj - zj.mean(dim=0, keepdim=True)
                zj_std = zj_c.std(dim=0, keepdim=True).clamp_min(1e-6)
                corr = ((zj_c / zj_std).T @ (r_c / r_var.sqrt().clamp_min(1e-6))).abs() / N
                top_idx = torch.topk(corr, k=8).indices
                zj = zj[:, top_idx]

            phi = torch.cat([zj, zj.pow(2)], dim=-1)
            phi_c = phi - phi.mean(dim=0, keepdim=True)
            phi_std = phi_c.std(dim=0, keepdim=True).clamp_min(1e-6)
            phi_n = phi_c / phi_std
            p_dim = phi_n.shape[1]

            gram = (phi_n.T @ phi_n) / N + 0.08 * torch.eye(p_dim, device=slots.device, dtype=slots.dtype)
            rhs = (phi_n.T @ r_c) / N
            beta = torch.linalg.solve(gram, rhs)
            r_hat = phi_n @ beta

            r2 = torch.clamp(1.0 - (r_c - r_hat).pow(2).mean() / (r_var + 1e-6), 0.0, 1.0)
            null_bias = float(p_dim) / max(1.0, float(N - 1))
            adj_r2 = torch.clamp(r2 - 1.25 * null_bias, min=0.0)
            pig_scores[j] = adj_r2 * r_var

        return pig_scores

    @torch.no_grad()
    def step_gate(
        self,
        slots: torch.Tensor,
        beneficial_grad_sens: torch.Tensor,
        sys_residual: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Executes medium-timescale (tau_gate) dual-signal update."""
        self.sens_ema.mul_(0.6).add_(beneficial_grad_sens.detach(), alpha=0.4)
        if step % self.shadow_stride == 0:
            pig_curr = self.compute_pig_surrogate(slots, sys_residual)
            self.pig_ema.mul_(self.ema_decay).add_(pig_curr, alpha=1.0 - self.ema_decay)

        new_w = self.weights.clone()
        for j in range(self.num_slots):
            cost_j = self.lambda_energy * self.slot_costs[j]
            if self.weights[j] > self.dormant_thresh:
                net_active = (self.sens_ema[j] + self.pig_ema[j]) - cost_j
                new_w[j] = self.weights[j] + self.lr_prune * net_active
            else:
                net_pig = self.pig_ema[j] - 0.5 * cost_j
                if net_pig > 0.01:
                    new_w[j] = self.weights[j] + self.lr_recruit * net_pig + 0.08
                else:
                    new_w[j] = self.weights[j] * 0.85

        self.weights.copy_(torch.clamp(new_w, 0.0, 1.0))
        return self.weights, self.pig_ema


class SurpriseGatedPlasticityController:
    """
    Manages Four-Timescale Singular Perturbation scheduling (tau_inv << tau_gate << tau_phys << tau_meta)
    and computes the Surprise-Gated Plasticity scalar gamma_plast(t) (Eq. 7.47).
    """

    def __init__(
        self,
        gate_interval: int = 2,
        phys_interval: int = 4,
        meta_interval: int = 20,
        surprise_thresh: float = 0.20,
        surprise_kappa: float = 6.0,
    ):
        self.gate_interval = gate_interval
        self.phys_interval = phys_interval
        self.meta_interval = meta_interval
        self.surprise_thresh = surprise_thresh
        self.surprise_kappa = surprise_kappa

    def should_update_gate(self, step: int) -> bool:
        return step % self.gate_interval == 0

    def should_update_physics(self, step: int) -> bool:
        return step % self.phys_interval == 0

    def should_check_meta_falsification(self, step: int) -> bool:
        return step > 0 and (step % self.meta_interval == 0)

    def compute_gamma_plast(self, sys_res_mag: float, max_pig: float) -> float:
        """
        gamma_plast -> 0 when dormant physical slots already explain task residuals (protects physics);
        gamma_plast -> 1 when NO existing slot explains systematic residual (triggers manifold expansion).
        """
        arg = self.surprise_kappa * (sys_res_mag - max_pig - self.surprise_thresh)
        arg = max(-20.0, min(20.0, arg))
        return float(1.0 / (1.0 + math.exp(-arg)))
