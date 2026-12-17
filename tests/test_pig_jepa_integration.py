"""
Integration & Verification Suite for Physical-Monism PIG-JEPA on Official Meta V-JEPA 2.

Verifies all 4 timescales and core theoretical invariants:
1. Official `VisionTransformerPredictorAC` checkpoint warm-start into `EpistemicVisionTransformerPredictorAC`;
2. Dual-Signal PIG Gate Noisy-TV immunity and gradient-free dormant-slot recruitment;
3. Levenberg-Marquardt `FastLoopDynamicsInversion` Fisher trace, contraction ratio, and Cauchy occlusion downweighting;
4. Ultra-Slow `ThermodynamicBudgetMonitor` compute throttling & `DualFalsificationEngine` (epistemic + Goodhart);
5. Risk-Aware `PIGLatentMPCPlanner` CEM planning & `PhysicalSlotAdapter.reconfigure_slot` (U_epi);
6. End-to-end 4-timescale online loop + checkpoint save/load roundtrip.
"""

import sys
import tempfile
from pathlib import Path

# Ensure official vjepa2 root is on PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.models.ac_predictor import VisionTransformerPredictorAC
from src.models.pig_jepa import (
    DualFalsificationEngine,
    DualSignalPIGGate,
    EpistemicVisionTransformerPredictorAC,
    FastLoopDynamicsInversion,
    PIGVJEPA2Config,
    PIGVJEPA2WorldModel,
    PhysicalSlotAdapter,
    ThermodynamicBudgetMonitor,
    ThermodynamicConfig,
)


def test_official_ac_predictor_warmstart():
    torch.manual_seed(0)
    kwargs = dict(
        img_size=(64, 64),
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=64,
        predictor_embed_dim=64,
        depth=2,
        num_heads=4,
        action_embed_dim=7,
        use_rope=True,
        is_frame_causal=True,
    )
    official_pred = VisionTransformerPredictorAC(**kwargs)
    epistemic_pred = EpistemicVisionTransformerPredictorAC(ensemble_size=4, **kwargs)
    epistemic_pred.load_from_official_ac_predictor(official_pred.state_dict())

    B, T_tok, P = 2, 2, 16
    x = torch.randn(B, T_tok * P, 64)
    actions = torch.randn(B, T_tok, 7)
    states = torch.randn(B, T_tok, 7)

    mean_p, epi_var, ale_var, head_preds = epistemic_pred.forward_epistemic(x, actions, states)
    assert mean_p.shape == (B, T_tok * P, 64)
    assert epi_var.shape == (B, T_tok * P, 64)
    assert ale_var.shape == (B, T_tok * P, 64)
    assert head_preds.shape == (4, B, T_tok * P, 64)
    assert (epi_var >= 0).all() and (ale_var > 0).all()
    print("[PASS] test_official_ac_predictor_warmstart")


def test_pig_gate_recruitment_and_noisy_tv_immunity():
    torch.manual_seed(1)
    gate = DualSignalPIGGate(num_slots=3, lambda_energy=0.05, shadow_stride=1)
    gate.weights.copy_(torch.tensor([1.0, 0.0, 0.0]))

    B, T, d_s = 32, 2, 4
    z0 = torch.randn(B, T, d_s)
    z1_critical = torch.randn(B, T, d_s)
    z2_noisy_tv = torch.randn(B, T, d_s) * 5.0
    slots = torch.stack([z0, z1_critical, z2_noisy_tv], dim=2)

    sys_residual = (1.5 * z1_critical[:, :, 0:1] - 0.8 * z1_critical[:, :, 1:2].pow(2))
    zero_grad_for_dormant = torch.tensor([0.3, 0.0, 0.0])

    for step in range(8):
        w, pig = gate.step_gate(slots, zero_grad_for_dormant, sys_residual, step)

    assert w[1].item() > 0.5, f"Dormant critical Slot 1 failed to recruit: w1={w[1].item():.3f}"
    assert w[2].item() < 0.05, f"Noisy-TV Slot 2 was falsely recruited: w2={w[2].item():.3f}"
    print(f"[PASS] test_pig_gate_recruitment_and_noisy_tv_immunity (w={w.tolist()}, pig={pig.tolist()})")


def test_fast_loop_inversion_fisher_and_occlusion():
    torch.manual_seed(2)
    adapter = PhysicalSlotAdapter(embed_dim=64, state_dim=7, num_slots=4, slot_dim=16)
    inv = FastLoopDynamicsInversion(inv_steps=3)

    B, T_tok = 4, 2
    tokens = torch.randn(B, T_tok * 16, 64)
    states = torch.randn(B, T_tok, 7)
    z_init, vis_clean = adapter(tokens, states, T_tok)
    z_prior = z_init.detach() + 0.1 * torch.randn_like(z_init)

    z_post_clean, info_clean = inv(adapter, z_init, z_prior, vis_clean, states)
    z_post_occ, info_occ = inv(adapter, z_init, z_prior, vis_clean * 15.0 + 10.0, states)

    assert z_post_clean.shape == z_init.shape
    assert float(info_clean["joint_fisher_trace"].item()) > 0.0
    assert float(info_occ["vis_weight_eff"].mean().item()) < float(info_clean["vis_weight_eff"].mean().item())
    print(
        f"[PASS] test_fast_loop_inversion_fisher_and_occlusion "
        f"(vis_w clean={info_clean['vis_weight_eff'].mean().item():.3f} -> occ={info_occ['vis_weight_eff'].mean().item():.3f}, "
        f"fisher={info_clean['joint_fisher_trace'].item():.3f})"
    )


def test_thermodynamic_budget_and_dual_falsification():
    t_cfg = ThermodynamicConfig(
        initial_budget=100.0,
        warning_budget=35.0,
        critical_budget=15.0,
        epistemic_window=8,
        viability_window=12,
        epistemic_thresh=0.5,
        viability_thresh=0.1,
    )
    mon = ThermodynamicBudgetMonitor(t_cfg)
    assert mon.recommended_inv_steps(4) == 4
    mon.budget = 25.0
    assert mon.recommended_inv_steps(4) == 2
    mon.budget = 10.0
    assert mon.recommended_inv_steps(4) == 1
    assert not mon.can_afford_reconfiguration(4.0)

    fals = DualFalsificationEngine(t_cfg)
    # Feed rising proxy value + falling survival gain + high uneliminable residual
    for i in range(12):
        fals.record(
            uneliminable_residual=0.85,
            e_cost=0.80,
            e_gain=max(0.1, 0.70 - 0.05 * i),
            proxy_value=0.1 + 0.2 * i,
        )
    phi_epi, phi_viab, trig_epi, trig_viab = fals.evaluate()
    assert trig_epi and phi_epi > 0.0, f"Expected epistemic falsification trigger: phi_epi={phi_epi}"
    assert trig_viab and phi_viab > 0.0, f"Expected viability/Goodhart trigger: phi_viab={phi_viab}"
    print(f"[PASS] test_thermodynamic_budget_and_dual_falsification (phi_epi={phi_epi:.3f}, phi_viab={phi_viab:.3f})")


def test_latent_mpc_planner_and_slot_reconfiguration():
    torch.manual_seed(3)
    cfg = PIGVJEPA2Config(
        img_size=(64, 64), patch_size=16, num_frames=4, tubelet_size=2,
        embed_dim=64, encoder_depth=1, encoder_num_heads=4,
        predictor_embed_dim=64, predictor_depth=1, predictor_num_heads=4,
        action_embed_dim=7, ensemble_size=2, num_slots=4, slot_dim=16, inv_steps=2,
    )
    model = PIGVJEPA2WorldModel(cfg)
    model.planner.num_samples = 8
    model.planner.num_elites = 3
    model.planner.num_iters = 2

    B = 2
    T_tok = cfg.num_frames // cfg.tubelet_size
    video = torch.randn(B, 3, cfg.num_frames, 64, 64)
    states = torch.randn(B, T_tok, cfg.action_embed_dim)

    act_opt, plan_info = model.plan_actions(video, states)
    assert act_opt.shape == (B, T_tok, cfg.action_embed_dim)
    assert (act_opt >= model.planner.action_min).all() and (act_opt <= model.planner.action_max).all()
    assert torch.isfinite(torch.tensor(plan_info["plan_best_score"]))

    model.slot_adapter.reconfigure_slot(2)
    tokens = model.encoder(video)
    z_after, _ = model.slot_adapter(tokens, states, T_tok)
    assert z_after.shape == (B, T_tok, cfg.num_slots, cfg.slot_dim) and torch.isfinite(z_after).all()
    print(f"[PASS] test_latent_mpc_planner_and_slot_reconfiguration (plan_info={plan_info})")


def test_end_to_end_pig_vjepa2_online_steps():
    torch.manual_seed(42)
    cfg = PIGVJEPA2Config(
        img_size=(64, 64),
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=64,
        encoder_depth=2,
        encoder_num_heads=4,
        predictor_embed_dim=64,
        predictor_depth=2,
        predictor_num_heads=4,
        action_embed_dim=7,
        ensemble_size=4,
        num_slots=4,
        slot_dim=16,
        inv_steps=3,
    )
    model = PIGVJEPA2WorldModel(cfg)
    opt_phys = torch.optim.Adam(model.physical_parameters(), lr=cfg.lr_phys)
    opt_val = torch.optim.Adam(model.value_parameters(), lr=cfg.lr_value)

    B = 4
    T_tok = cfg.num_frames // cfg.tubelet_size
    for step in range(6):
        video = torch.randn(B, 3, cfg.num_frames, 64, 64)
        if step == 3:
            video = video * 10.0
        actions = torch.randn(B, T_tok, cfg.action_embed_dim)
        states = torch.randn(B, T_tok, cfg.action_embed_dim)
        target_vals = -(states[:, :, 0:1].pow(2) + 0.5 * states[:, :, 1:2].pow(2))

        metrics = model.step_online(video, actions, states, target_vals, opt_phys, opt_val, step)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), f"Non-finite metrics: {metrics}"
        for required_key in (
            "joint_fisher_trace", "contraction_rho", "budget", "e_cost", "e_gain",
            "phi_epistemic", "phi_viability", "reconf_epi", "reconf_val",
        ):
            assert required_key in metrics, f"Missing metric: {required_key}"

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_ckpt.pt"
        model.save_checkpoint(ckpt_path, step=5, opt_phys=opt_phys, opt_value=opt_val)
        reloaded, loaded_step = PIGVJEPA2WorldModel.load_checkpoint(ckpt_path)
        assert loaded_step == 5
        assert abs(reloaded.budget_monitor.budget - model.budget_monitor.budget) < 1e-6

    print(f"[PASS] test_end_to_end_pig_vjepa2_online_steps (final metrics: {metrics})")


if __name__ == "__main__":
    test_official_ac_predictor_warmstart()
    test_pig_gate_recruitment_and_noisy_tv_immunity()
    test_fast_loop_inversion_fisher_and_occlusion()
    test_thermodynamic_budget_and_dual_falsification()
    test_latent_mpc_planner_and_slot_reconfiguration()
    test_end_to_end_pig_vjepa2_online_steps()
    print("ALL OFFICIAL V-JEPA 2 + PIG-JEPA INTEGRATION TESTS PASSED!")
