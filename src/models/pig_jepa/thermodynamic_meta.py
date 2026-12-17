"""
Thermodynamic Survival Budget Monitor, Dual-Falsification Engine, and
Structural Reconfiguration Operators (Monograph Ch. 7, Sec. 7.5 & Eq. 7.37-7.40).

Implements the ultra-slow timescale (tau_meta):
1. ThermodynamicBudgetMonitor: tracks B(t) = B_0 + sum(E_gain - E_cost) > 0 across
   action energy, sensing/slot info energy, fast-loop compute energy, and structural
   reconfiguration cost, dynamically throttling fast-loop steps when B(t) is low.
2. DualFalsificationEngine:
   - Phi_epistemic: sliding-window uneliminable multimodal residual test -> triggers U_epi
     (physical manifold slot expansion / re-initialization).
   - Phi_viability: long-horizon energy deficit + Goodhart divergence test -> triggers U_val
     (value-scale energy price lambda_E and epistemic risk aversion beta_epi recalibration).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

import numpy as np
import torch


@dataclass
class ThermodynamicConfig:
    initial_budget: float = 100.0
    warning_budget: float = 35.0
    critical_budget: float = 15.0
    cost_per_active_slot: float = 0.08
    cost_per_shadow_slot: float = 0.008
    cost_per_inv_step: float = 0.05
    cost_action_coeff: float = 0.04
    cost_reconf_epi: float = 4.0
    cost_reconf_val: float = 2.5
    epistemic_window: int = 16
    viability_window: int = 32
    epistemic_thresh: float = 0.55
    viability_thresh: float = 0.15


class ThermodynamicBudgetMonitor:
    """Tracks non-equilibrium survival energy budget B(t) > 0 and compute throttling."""

    def __init__(self, cfg: ThermodynamicConfig):
        self.cfg = cfg
        self.budget: float = cfg.initial_budget
        self.total_cost: float = 0.0
        self.total_gain: float = 0.0
        self.step_count: int = 0

    def compute_step_cost(
        self,
        active_slots: int,
        dormant_slots: int,
        inv_steps_used: int,
        action_norm_sq: float,
        reconf_epi: bool = False,
        reconf_val: bool = False,
    ) -> float:
        c = self.cfg
        e_info = active_slots * c.cost_per_active_slot + dormant_slots * c.cost_per_shadow_slot
        e_comp = inv_steps_used * c.cost_per_inv_step
        e_act = c.cost_action_coeff * action_norm_sq
        e_reconf = (c.cost_reconf_epi if reconf_epi else 0.0) + (c.cost_reconf_val if reconf_val else 0.0)
        return float(e_info + e_comp + e_act + e_reconf)

    def update(self, e_cost: float, e_gain: float) -> Dict[str, float]:
        self.step_count += 1
        self.total_cost += e_cost
        self.total_gain += e_gain
        self.budget = max(0.0, self.budget + (e_gain - e_cost))
        return {
            "budget": self.budget,
            "e_cost": e_cost,
            "e_gain": e_gain,
            "net_energy_rate": (self.total_gain - self.total_cost) / max(1, self.step_count),
        }

    def recommended_inv_steps(self, nominal_steps: int) -> int:
        """Dynamic compute shunting (Monograph Fig. 8.2) when B(t) enters warning/critical zone."""
        if self.budget < self.cfg.critical_budget:
            return 1
        if self.budget < self.cfg.warning_budget:
            return max(1, nominal_steps // 2)
        return nominal_steps

    def can_afford_reconfiguration(self, cost: float) -> bool:
        return (self.budget - cost) > self.cfg.critical_budget


class DualFalsificationEngine:
    """
    Implements the Dual-Falsification Meta-Evolution Operator (Eq. 7.37 - 7.39):
      - Phi_epistemic(M_k; D_{t-W:t}): window mean uneliminable multimodal residual - tau_epi
      - Phi_viability(M_k; H_{t-L:t}): window energy deficit + Goodhart proxy-vs-viability divergence
    """

    def __init__(self, cfg: ThermodynamicConfig):
        self.cfg = cfg
        self.res_window: Deque[float] = deque(maxlen=cfg.epistemic_window)
        self.deficit_window: Deque[float] = deque(maxlen=cfg.viability_window)
        self.proxy_val_window: Deque[float] = deque(maxlen=cfg.viability_window)
        self.surv_gain_window: Deque[float] = deque(maxlen=cfg.viability_window)
        self.epi_reconf_count: int = 0
        self.val_reconf_count: int = 0

    def record(
        self,
        uneliminable_residual: float,
        e_cost: float,
        e_gain: float,
        proxy_value: float,
    ) -> None:
        self.res_window.append(float(uneliminable_residual))
        self.deficit_window.append(float(e_cost - e_gain))
        self.proxy_val_window.append(float(proxy_value))
        self.surv_gain_window.append(float(e_gain))

    def _goodhart_divergence(self) -> float:
        """
        Detects Goodhart's Law: proxy value rising while physical survival energy gain falls.
        Returns non-negative divergence d_Goodhart >= 0.
        """
        if len(self.proxy_val_window) < 8:
            return 0.0
        half = len(self.proxy_val_window) // 2
        p_arr = np.asarray(self.proxy_val_window, dtype=np.float64)
        s_arr = np.asarray(self.surv_gain_window, dtype=np.float64)
        proxy_trend = float(p_arr[half:].mean() - p_arr[:half].mean())
        surv_trend = float(s_arr[half:].mean() - s_arr[:half].mean())
        # Goodhart occurs when proxy improves (>0) while real survival degrades (<0)
        if proxy_trend > 0.0 and surv_trend < 0.0:
            return float(proxy_trend * abs(surv_trend))
        return 0.0

    def evaluate(self) -> Tuple[float, float, bool, bool]:
        """
        Returns:
            phi_epistemic, phi_viability, trigger_epi, trigger_val
        """
        if len(self.res_window) < self.cfg.epistemic_window:
            phi_epi = -1.0
        else:
            phi_epi = float(np.mean(self.res_window)) - self.cfg.epistemic_thresh

        if len(self.deficit_window) < self.cfg.viability_window:
            phi_viab = -1.0
        else:
            mean_deficit = float(np.mean(self.deficit_window))
            d_goodhart = self._goodhart_divergence()
            phi_viab = mean_deficit + 0.5 * d_goodhart - self.cfg.viability_thresh

        return phi_epi, phi_viab, (phi_epi > 0.0), (phi_viab > 0.0)
