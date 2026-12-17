"""
Physical-Monism Modular Slot Adapter for Official V-JEPA 2 Token Streams.

Includes `reconfigure_slot()` invoked by the slow-scale epistemic falsification
operator U_epi when persistent uneliminable residuals indicate a missing or
collapsed physical degree of freedom on the unified physical manifold Z_k.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicalSlotAdapter(nn.Module):
    """
    Slot-Attention / Modular Physical Factor Bank on top of V-JEPA 2 patch tokens.
    Preserves Physical Monism: there is only ONE unified physical manifold Z_k;
    downstream tasks only induce a local metric mask w_tau over these K slots.
    """

    def __init__(
        self,
        embed_dim: int,
        state_dim: int,
        num_slots: int = 8,
        slot_dim: int = 64,
        num_routing_iters: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.state_dim = state_dim
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_routing_iters = num_routing_iters

        self.slot_mu = nn.Parameter(torch.randn(1, 1, num_slots, slot_dim) * 0.05)
        self.slot_logsigma = nn.Parameter(torch.full((1, 1, num_slots, slot_dim), -2.5))

        self.norm_tokens = nn.LayerNorm(embed_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.to_k = nn.Linear(embed_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(embed_dim, slot_dim, bias=False)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_gru = nn.GRUCell(slot_dim, slot_dim)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Linear(slot_dim * 2, slot_dim),
        )

        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.GELU(),
        )

        self.dec_vis_slots = nn.ModuleList([
            nn.Sequential(nn.Linear(slot_dim, slot_dim), nn.GELU(), nn.Linear(slot_dim, embed_dim))
            for _ in range(num_slots)
        ])
        self.dec_state_slots = nn.ModuleList([
            nn.Sequential(
                nn.Linear(slot_dim, max(8, slot_dim // 2)),
                nn.GELU(),
                nn.Linear(max(8, slot_dim // 2), state_dim),
            )
            for _ in range(num_slots)
        ])

    @torch.no_grad()
    def reconfigure_slot(self, slot_idx: int) -> None:
        """
        Cognitive Structure Reconfiguration Operator U_epi (Monograph Eq. 7.39):
        Re-initializes a dormant/collapsed physical slot prototype and its factorized
        decoders to absorb newly discovered physical degrees of freedom exposed by
        persistent epistemic falsification (Phi_epistemic > 0).
        """
        nn.init.normal_(self.slot_mu.data[:, :, slot_idx, :], mean=0.0, std=0.1)
        self.slot_logsigma.data[:, :, slot_idx, :].fill_(-2.0)
        for m in list(self.dec_vis_slots[slot_idx].modules()) + list(self.dec_state_slots[slot_idx].modules()):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        states: torch.Tensor,
        num_frames_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = patch_tokens.shape
        T = num_frames_tokens
        P = N // T
        tokens = patch_tokens.view(B, T, P, D)
        vis_summary = tokens.mean(dim=2)

        tokens_norm = self.norm_tokens(tokens)
        k = self.to_k(tokens_norm)
        v = self.to_v(tokens_norm)

        mu = self.slot_mu.expand(B, T, -1, -1)
        if self.training:
            sigma = torch.exp(self.slot_logsigma.clamp(-5.0, 0.5)).expand(B, T, -1, -1)
            slots = mu + sigma * torch.randn_like(mu)
        else:
            slots = mu

        state_emb = self.state_proj(states).unsqueeze(2)
        scale = self.slot_dim ** -0.5

        for _ in range(self.num_routing_iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            attn_logits = torch.einsum("btkd,btpd->btkp", q, k) * scale
            attn = F.softmax(attn_logits, dim=2)
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
            updates = torch.einsum("btkp,btpd->btkd", attn, v) + 0.25 * state_emb

            slots = self.slot_gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim),
            ).view(B, T, self.num_slots, self.slot_dim)
            slots = slots + self.slot_mlp(slots)

        return slots, vis_summary

    def decode_modalities(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vis_hat = sum(self.dec_vis_slots[k](slots[..., k, :]) for k in range(self.num_slots))
        state_hat = sum(self.dec_state_slots[k](slots[..., k, :]) for k in range(self.num_slots))
        return vis_hat, state_hat

    @staticmethod
    def cross_slot_decorrelation_loss(slots: torch.Tensor) -> torch.Tensor:
        K, d_s = slots.shape[-2], slots.shape[-1]
        flat = slots.reshape(-1, K * d_s)
        if flat.shape[0] <= 1:
            return flat.new_tensor(0.0)
        std = torch.sqrt(flat.var(dim=0) + 1e-4)
        loss_var = F.relu(1.0 - std).mean()
        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / (flat.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        block_mask = torch.ones_like(cov)
        for s_idx in range(K):
            a0, a1 = s_idx * d_s, (s_idx + 1) * d_s
            block_mask[a0:a1, a0:a1] = 0.2
        loss_cov = (off_diag.pow(2) * block_mask).mean()
        return loss_var + 0.35 * loss_cov
