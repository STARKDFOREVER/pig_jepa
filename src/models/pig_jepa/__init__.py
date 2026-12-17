"""
Physical-Monism PIG-JEPA extension package built on top of Meta's official V-JEPA 2 codebase.
"""

from src.models.pig_jepa.epistemic_ac_predictor import EpistemicVisionTransformerPredictorAC
from src.models.pig_jepa.fast_loop_inversion import FastLoopDynamicsInversion
from src.models.pig_jepa.mpc_planner import PIGLatentMPCPlanner
from src.models.pig_jepa.physical_slots import PhysicalSlotAdapter
from src.models.pig_jepa.pig_gate_and_plasticity import (
    DistributionalValueHead,
    DualSignalPIGGate,
    SurpriseGatedPlasticityController,
)
from src.models.pig_jepa.pig_vjepa2_system import PIGVJEPA2Config, PIGVJEPA2WorldModel
from src.models.pig_jepa.thermodynamic_meta import (
    DualFalsificationEngine,
    ThermodynamicBudgetMonitor,
    ThermodynamicConfig,
)

__all__ = [
    "EpistemicVisionTransformerPredictorAC",
    "FastLoopDynamicsInversion",
    "PIGLatentMPCPlanner",
    "PhysicalSlotAdapter",
    "DistributionalValueHead",
    "DualSignalPIGGate",
    "SurpriseGatedPlasticityController",
    "ThermodynamicConfig",
    "ThermodynamicBudgetMonitor",
    "DualFalsificationEngine",
    "PIGVJEPA2Config",
    "PIGVJEPA2WorldModel",
]
