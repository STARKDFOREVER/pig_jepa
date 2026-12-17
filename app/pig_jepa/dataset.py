"""
Multimodal Video-Physics Dataset & NPZ Trajectory Loader for PIG-VJEPA2.

Supports two modes:
1. `SyntheticVideoPhysicsStream`: Online rendered [B, 3, T, H, W] RGB video clips
   showing a controlled physical object (kinematics), a contact/thermal visual indicator
   (latent physical regime that becomes task-critical in Phase 2), and an animated
   high-entropy Noisy-TV background strip, paired with continuous actions, proprioceptive
   states, visual occlusion bursts, and endogenous physical task potentials.
2. `NPZTrajectoryDataset`: Loads real robotics/embodied trajectory `.npz` files
   containing `video [T, C, H, W]`, `actions [T, A]`, `states [T, S]`, `values [T, 1]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticVideoPhysicsStream:
    """
    Fast vectorized RGB video-physics generator for end-to-end training, evaluation,
    and benchmarking of V-JEPA 2-AC and Physical-Monism PIG-VJEPA2.
    """

    def __init__(
        self,
        batch_size: int = 8,
        img_size: Tuple[int, int] = (64, 64),
        num_frames: int = 4,
        tubelet_size: int = 2,
        action_dim: int = 7,
        occlusion_prob: float = 0.20,
        noisy_tv_strength: float = 1.0,
        phase2_step: int = 60,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ):
        self.B = batch_size
        self.H, self.W = img_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.T_tok = num_frames // tubelet_size
        self.action_dim = action_dim
        self.occlusion_prob = occlusion_prob
        self.noisy_tv_strength = noisy_tv_strength
        self.phase2_step = phase2_step
        self.device = torch.device(device)

        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        # Precompute normalized pixel coordinate grid [1, H, W]
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.H, device=self.device),
            torch.linspace(-1.0, 1.0, self.W, device=self.device),
            indexing="ij",
        )
        self.grid_x = xx.unsqueeze(0)
        self.grid_y = yy.unsqueeze(0)

    def _render_frame(
        self,
        pos_x: torch.Tensor,
        pos_y: torch.Tensor,
        thermal: torch.Tensor,
        occluded: bool,
    ) -> torch.Tensor:
        """Vectorized rendering of [B, 3, H, W] RGB physical scene + Noisy-TV border."""
        B, H, W = pos_x.shape[0], self.H, self.W
        img = torch.zeros(B, 3, H, W, device=self.device)

        # Controlled moving physical body (bright cyan-blue Gaussian disk)
        dx = self.grid_x - pos_x.view(B, 1, 1)
        dy = self.grid_y - pos_y.view(B, 1, 1)
        disk = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * 0.14 ** 2))
        img[:, 1] += 0.85 * disk
        img[:, 2] += 1.00 * disk

        # Thermal / contact-friction physical cue (warm amber glow in lower quadrant)
        t_intensity = torch.sigmoid(1.5 * thermal).view(B, 1, 1)
        cue = torch.exp(-((self.grid_x + 0.55).pow(2) + (self.grid_y - 0.55).pow(2)) / (2.0 * 0.16 ** 2))
        img[:, 0] += t_intensity * cue
        img[:, 1] += 0.45 * t_intensity * cue

        # High-entropy Noisy-TV animated background strip (top 25% of frame)
        if self.noisy_tv_strength > 0.0:
            tv_h = H // 4
            noise_patch = torch.randn(B, 3, tv_h, W, generator=self.rng, device=self.device)
            img[:, :, :tv_h, :] = 0.5 + 0.45 * self.noisy_tv_strength * torch.tanh(noise_patch)

        # Simulated camera occlusion / sensor blackout
        if occluded:
            mask = torch.zeros_like(img)
            img = 0.08 * img + 0.92 * (mask + 0.65 * torch.randn(img.shape, generator=self.rng, device=self.device))

        return torch.clamp(img, -2.0, 2.0)

    def sample_batch(
        self,
        step: int,
        force_occlusion: bool | None = None,
        force_phase: int | None = None,
    ) -> Dict[str, torch.Tensor | bool]:
        """Generates one batch of multimodal video clips, actions, states, and task potentials."""
        B, T = self.B, self.num_frames
        phase = force_phase if force_phase is not None else (1 if step < self.phase2_step else 2)
        occluded = (
            force_occlusion
            if force_occlusion is not None
            else (torch.rand(1, generator=self.rng, device=self.device).item() < self.occlusion_prob)
        )

        pos_x = (torch.rand(B, generator=self.rng, device=self.device) * 1.2 - 0.6)
        pos_y = (torch.rand(B, generator=self.rng, device=self.device) * 1.2 - 0.6)
        vel_x = torch.randn(B, generator=self.rng, device=self.device) * 0.25
        vel_y = torch.randn(B, generator=self.rng, device=self.device) * 0.25
        thermal = torch.randn(B, generator=self.rng, device=self.device) * 0.8
        friction = torch.randn(B, generator=self.rng, device=self.device) * 0.6

        frames, actions_all, states_all, values_all = [], [], [], []
        for t in range(T):
            act = torch.randn(B, self.action_dim, generator=self.rng, device=self.device) * 0.6
            vel_x = 0.85 * vel_x + 0.25 * act[:, 0] - 0.10 * pos_x
            vel_y = 0.85 * vel_y + 0.25 * act[:, 1] - 0.10 * pos_y
            pos_x = torch.clamp(pos_x + 0.25 * vel_x, -0.85, 0.85)
            pos_y = torch.clamp(pos_y + 0.25 * vel_y, -0.85, 0.85)
            thermal = torch.clamp(0.92 * thermal + 0.20 * torch.sin(torch.tensor(0.2 * (step + t))) + 0.05 * friction, -2.0, 2.0)
            friction = torch.clamp(0.90 * friction - 0.15 * thermal, -2.0, 2.0)

            frame_t = self._render_frame(pos_x, pos_y, thermal, occluded)
            # Proprioceptive / tactile state vector [B, action_dim]
            state_vec = torch.zeros(B, self.action_dim, device=self.device)
            state_vec[:, 0] = pos_x
            state_vec[:, 1] = pos_y
            state_vec[:, 2] = vel_x
            state_vec[:, 3] = vel_y
            state_vec[:, 4] = thermal
            state_vec[:, 5] = friction
            if self.action_dim > 6:
                state_vec[:, 6] = act[:, 0] * 0.1

            # Endogenous physical task potential U_tau(s)
            if phase == 1:
                val_t = -(pos_x.pow(2) + pos_y.pow(2) + 0.2 * (vel_x.pow(2) + vel_y.pow(2)))
            else:
                target_x = 0.65 * torch.tanh(thermal)
                target_y = 0.45 * torch.tanh(friction)
                val_t = -((pos_x - target_x).pow(2) + (pos_y - target_y).pow(2) + 0.15 * (vel_x.pow(2) + vel_y.pow(2)))

            frames.append(frame_t)
            actions_all.append(act)
            states_all.append(state_vec)
            values_all.append(val_t.unsqueeze(-1))

        video = torch.stack(frames, dim=2)  # [B, 3, T, H, W]
        # Downsample actions/states/values to tubelet token rate T_tok = T // tubelet_size
        stride = self.tubelet_size
        actions_tok = torch.stack(actions_all, dim=1)[:, ::stride, :]
        states_tok = torch.stack(states_all, dim=1)[:, ::stride, :]
        values_tok = torch.stack(values_all, dim=1)[:, ::stride, :]

        return {
            "video": video,
            "actions": actions_tok,
            "states": states_tok,
            "values": values_tok,
            "occluded": occluded,
            "phase": phase,
        }


class NPZTrajectoryDataset(Dataset):
    """Loads real `.npz` robotics video-action-state trajectories for offline/online fine-tuning."""

    def __init__(self, data_dir: str | Path, num_frames: int = 4, tubelet_size: int = 2):
        self.files: List[Path] = sorted(Path(data_dir).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz trajectory files found in {data_dir}")
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        d = np.load(self.files[idx])
        video = torch.from_numpy(d["video"][: self.num_frames]).float().permute(1, 0, 2, 3)  # [C, T, H, W]
        actions = torch.from_numpy(d["actions"][: self.num_frames : self.tubelet_size]).float()
        states = torch.from_numpy(d["states"][: self.num_frames : self.tubelet_size]).float()
        values = torch.from_numpy(d["values"][: self.num_frames : self.tubelet_size]).float()
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        return {"video": video, "actions": actions, "states": states, "values": values}
