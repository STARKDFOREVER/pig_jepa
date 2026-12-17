"""
Risk-Aware & Thermodynamics-Aware Latent MPC / CEM Planner for PIG-VJEPA2.

Extends V-JEPA 2-AC's action-conditioned energy-landscape planning to optimize
Eq. 7.36 on the local metric-projected unified physical manifold Pi_tau(z; w_tau):
    a* = argmax_a  E[ J_{k,tau}(z_hat(a)) - beta_epi * sigma_epi^2(a) - beta_E * ||a||^2 ]
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class PIGLatentMPCPlanner(nn.Module):
    """Cross-Entropy Method (CEM) continuous action planner in V-JEPA 2-AC latent space."""

    def __init__(
        self,
        action_dim: int = 7,
        num_samples: int = 32,
        num_elites: int = 8,
        num_iters: int = 3,
        action_min: float = -1.5,
        action_max: float = 1.5,
        beta_epistemic: float = 0.25,
        beta_energy: float = 0.05,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_iters = num_iters
        self.action_min = action_min
        self.action_max = action_max
        self.beta_epistemic = beta_epistemic
        self.beta_energy = beta_energy

    @torch.no_grad()
    def plan(
        self,
        world_model,
        video_clip: torch.Tensor,
        states: torch.Tensor,
        goal_slots: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Plans optimal action sequence [B, T_tok, action_dim] via latent CEM.
        If `goal_slots` is provided, minimizes metric-projected distance ||w_tau*(z_hat - z_goal)||^2;
        otherwise maximizes the distributional value head Q_mean(w_tau * z_hat).
        """
        device = video_clip.device
        B = video_clip.shape[0]
        cfg = world_model.cfg
        T_tok = cfg.num_frames // cfg.tubelet_size

        tokens = world_model.encoder(video_clip)
        w = world_model.gate.weights.view(1, 1, cfg.num_slots, 1)

        mean = torch.zeros(B, T_tok, self.action_dim, device=device)
        std = torch.ones(B, T_tok, self.action_dim, device=device) * 0.6

        best_score = None
        mean_epi_risk = 0.0

        for _ in range(self.num_iters):
            # Sample N candidate action sequences: [N, B, T_tok, A]
            eps = torch.randn(self.num_samples, B, T_tok, self.action_dim, device=device)
            candidates = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, self.action_min, self.action_max)

            scores = []
            risks = []
            for n in range(self.num_samples):
                pred_tok, epi_var, _, _ = world_model.predictor.forward_epistemic(tokens, candidates[n], states)
                z_pred, _ = world_model.slot_adapter(pred_tok, states, T_tok)
                z_masked = z_pred * w

                if goal_slots is not None:
                    task_obj = -((z_pred - goal_slots) * w).pow(2).mean(dim=(1, 2, 3))
                else:
                    q_mean, q_epi, _, _ = world_model.value_head(z_masked)
                    task_obj = q_mean.mean(dim=(1, 2)) - 0.1 * q_epi.mean(dim=(1, 2))

                epi_risk = epi_var.mean(dim=(1, 2))
                act_energy = candidates[n].pow(2).mean(dim=(1, 2))
                total_score = task_obj - self.beta_epistemic * epi_risk - self.beta_energy * act_energy
                scores.append(total_score)
                risks.append(epi_risk)

            scores_t = torch.stack(scores, dim=0)  # [N, B]
            risks_t = torch.stack(risks, dim=0)
            elite_idx = torch.topk(scores_t, k=self.num_elites, dim=0).indices  # [K_e, B]

            # Gather elites per batch item
            elites = torch.gather(
                candidates,
                dim=0,
                index=elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T_tok, self.action_dim),
            )
            mean = 0.7 * elites.mean(dim=0) + 0.3 * mean
            std = torch.clamp(elites.std(dim=0), min=0.05, max=1.0)
            best_score = float(scores_t.max(dim=0).values.mean().item())
            mean_epi_risk = float(risks_t.mean().item())

        return torch.clamp(mean, self.action_min, self.action_max), {
            "plan_best_score": best_score if best_score is not None else 0.0,
            "plan_mean_epi_risk": mean_epi_risk,
        }
