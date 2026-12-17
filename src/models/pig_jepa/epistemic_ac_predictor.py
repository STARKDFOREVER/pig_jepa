"""
Epistemic-Aware Action-Conditioned Predictor extending Meta's official V-JEPA 2-AC.

Directly subclasses `src.models.ac_predictor.VisionTransformerPredictorAC` to preserve
exact RoPE, ACBlock, causal action masks, and official checkpoint compatibility
(including stripping optional DDP `module.` prefixes), while replacing the single
deterministic projection head with an E-head epistemic ensemble and heteroscedastic
aleatoric variance head.
"""

from __future__ import annotations

from functools import partial
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ac_predictor import VisionTransformerPredictorAC


class EpistemicVisionTransformerPredictorAC(VisionTransformerPredictorAC):
    """
    Epistemic-Aware Ensemble Extension of official VisionTransformerPredictorAC.

    Outputs:
      - mean_pred: [B, T * H * W, embed_dim] ensemble mean latent prediction
      - epistemic_var: [B, T * H * W, embed_dim] inter-head disagreement (model ignorance)
      - aleatoric_var: [B, T * H * W, embed_dim] predicted irreducible physical stochasticity
      - head_preds: [E, B, T * H * W, embed_dim] individual ensemble predictions
    """

    def __init__(
        self,
        *args,
        ensemble_size: int = 4,
        embed_dim: int = 768,
        predictor_embed_dim: int = 1024,
        **kwargs,
    ):
        super().__init__(
            *args,
            embed_dim=embed_dim,
            predictor_embed_dim=predictor_embed_dim,
            **kwargs,
        )
        self.ensemble_size = ensemble_size
        self.embed_dim = embed_dim
        self.predictor_embed_dim = predictor_embed_dim

        # Lightweight epistemic ensemble projection heads sharing the official RoPE trunk
        self.ensemble_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(predictor_embed_dim, predictor_embed_dim // 2),
                nn.GELU(),
                nn.Linear(predictor_embed_dim // 2, embed_dim),
            )
            for _ in range(ensemble_size)
        ])
        # Heteroscedastic aleatoric variance head to separate irreducible stochasticity
        self.aleatoric_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)
        self.apply(self._init_weights)

    def load_from_official_ac_predictor(self, official_state_dict: Dict[str, torch.Tensor]) -> None:
        """
        Warm-starts the trunk from an official Meta V-JEPA 2-AC checkpoint
        (strips optional DDP `module.` prefix; strict=False so the new epistemic
        ensemble heads initialize cleanly).
        """
        cleaned_sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in official_state_dict.items()
        }
        missing, unexpected = self.load_state_dict(cleaned_sd, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading official V-JEPA 2-AC weights: {unexpected}")
        if "predictor_proj.weight" in cleaned_sd:
            with torch.no_grad():
                for idx, head in enumerate(self.ensemble_projs):
                    nn.init.normal_(head[-1].weight, std=self.init_std * (1.0 + 0.1 * idx))

    def forward_epistemic(
        self,
        x: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        extrinsics: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the official ACBlock causal trunk and branches into E epistemic heads."""
        x = self.predictor_embed(x)
        B, N_ctxt, D = x.size()
        T = N_ctxt // (self.grid_height * self.grid_width)

        s = self.state_encoder(states).unsqueeze(2)
        a = self.action_encoder(actions).unsqueeze(2)
        x = x.view(B, T, self.grid_height * self.grid_width, D)
        if self.use_extrinsics:
            e = self.extrinsics_encoder(extrinsics).unsqueeze(2)
            x = torch.cat([a, s, e, x], dim=2).flatten(1, 2)
        else:
            x = torch.cat([a, s, x], dim=2).flatten(1, 2)

        cond_tokens = 3 if self.use_extrinsics else 2
        attn_mask = self.attn_mask[: x.size(1), : x.size(1)].to(x.device, non_blocking=True)

        for blk in self.predictor_blocks:
            if self.use_activation_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    blk,
                    x,
                    mask=None,
                    attn_mask=attn_mask,
                    T=T,
                    H=self.grid_height,
                    W=self.grid_width,
                    action_tokens=cond_tokens,
                    use_reentrant=False,
                )
            else:
                x = blk(
                    x,
                    mask=None,
                    attn_mask=attn_mask,
                    T=T,
                    H=self.grid_height,
                    W=self.grid_width,
                    action_tokens=cond_tokens,
                )

        x = x.view(B, T, cond_tokens + self.grid_height * self.grid_width, D)
        x = x[:, :, cond_tokens:, :].flatten(1, 2)
        h = self.predictor_norm(x)

        # Residual anchor on official linear projection + E diverse epistemic heads
        base_out = self.predictor_proj(h)
        head_preds = torch.stack([base_out + head(h) for head in self.ensemble_projs], dim=0)
        mean_pred = head_preds.mean(dim=0)
        epistemic_var = head_preds.var(dim=0, unbiased=False)
        aleatoric_var = F.softplus(self.aleatoric_proj(h)) + 1e-4
        return mean_pred, epistemic_var, aleatoric_var, head_preds

    def forward(self, x, actions, states, extrinsics=None):
        """Drop-in compatible forward returning mean prediction tensor [B, N, D]."""
        mean_pred, _, _, _ = self.forward_epistemic(x, actions, states, extrinsics)
        return mean_pred


def vit_epistemic_ac_predictor(ensemble_size: int = 4, **kwargs) -> EpistemicVisionTransformerPredictorAC:
    return EpistemicVisionTransformerPredictorAC(
        ensemble_size=ensemble_size,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
