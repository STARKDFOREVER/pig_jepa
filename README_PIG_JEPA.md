# Physical-Monism PIG-JEPA Upgrade on Official Meta V-JEPA 2 (`facebookresearch/vjepa2`)

This repository is cloned directly from Meta's official [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) codebase and upgraded with a complete, architecturally consistent **Physical-Monism Pragmatic Information Gain JEPA (PIG-JEPA)** framework implementing all four coupled timescales ($\tau_{\text{inv}} \ll \tau_{\text{gate}} \ll \tau_{\text{phys}} \ll \tau_{\text{meta}}$) and closed-loop latent planning.

## Core Design Principles

1. **Physical Monism (Unified Physical Manifold)**: Tasks are never separated into an independent "task base". All task objectives emerge endogenously as potential fields $U_\tau$ on a single unified physical slot manifold $\mathcal{Z}_k$ (`PhysicalSlotAdapter`), inducing a local Riemannian metric contraction $\Pi_\tau(\mathbf{z}; \mathbf{w}_\tau) = \mathbf{w}_\tau \odot \mathbf{z}$.
2. **Official Meta V-JEPA 2 / V-JEPA 2-AC Compatibility**: Directly wraps Meta's `VisionTransformer` (`src/models/vision_transformer.py`) and subclasses `VisionTransformerPredictorAC` (`src/models/ac_predictor.py`), preserving 3D RoPE, causal action block masks, and official checkpoint warm-start (`load_official_vjepa2_weights`).
3. **Four-Timescale Singular Perturbation Architecture**:
   - **Fast ($\tau_{\text{inv}}$)** — `FastLoopDynamicsInversion`: Diagonal Gauss-Newton / Levenberg-Marquardt multimodal dynamics-as-fusion inversion with epistemic-variance-modulated dynamics precision, Cauchy occlusion downweighting, Joint Fisher trace, and empirical contraction ratio $\hat{\rho}$.
   - **Medium ($\tau_{\text{gate}}$)** — `DualSignalPIGGate` + `DistributionalValueHead`: Dual-signal PIG local metric gating (active value-gradient pruning + dormant gradient-free shadow-probe Adjusted-$R^2$ recruitment, immune to Noisy-TV distractors).
   - **Slow ($\tau_{\text{phys}}$)** — `EpistemicVisionTransformerPredictorAC` + `SurpriseGatedPlasticityController`: Multi-head epistemic/aleatoric V-JEPA 2-AC latent dynamics prediction with surprise-gated physical plasticity $\gamma_{\text{plast}}(t)$.
   - **Ultra-Slow ($\tau_{\text{meta}}$)** — `ThermodynamicBudgetMonitor` + `DualFalsificationEngine`: Tracks non-equilibrium survival energy budget $B(t) > 0$, dynamically throttles fast-loop compute steps under energy stress, and executes dual falsification ($\Phi_{\text{epistemic}} \to \mathcal{U}_{\text{epi}}$ slot reconfiguration; $\Phi_{\text{viability}} \text{ with Goodhart detection} \to \mathcal{U}_{\text{val}}$ energy shadow-price & risk recalibration).
4. **Closed-Loop Latent Planning** — `PIGLatentMPCPlanner`: Risk-aware and thermodynamics-aware Cross-Entropy Method (CEM) continuous action planner operating directly on the metric-projected V-JEPA 2-AC latent space.

## Added Modules & Scripts

| Path | Role |
| :--- | :--- |
| `src/models/pig_jepa/physical_slots.py` | Unified physical manifold slot adapter, multimodal decoders, decorrelation & `reconfigure_slot` ($\mathcal{U}_{\text{epi}}$) |
| `src/models/pig_jepa/epistemic_ac_predictor.py` | Subclass of official `VisionTransformerPredictorAC` with epistemic/aleatoric uncertainty & official warm-start |
| `src/models/pig_jepa/fast_loop_inversion.py` | Gauss-Newton / Levenberg-Marquardt fast-loop inversion with Cauchy occlusion robustness & Fisher diagnostics |
| `src/models/pig_jepa/pig_gate_and_plasticity.py` | Dual-signal PIG gate, distributional ensemble value head, and 4-timescale surprise-gated plasticity controller |
| `src/models/pig_jepa/thermodynamic_meta.py` | Survival energy budget monitor $B(t)$ with compute throttling & dual-falsification engine (incl. Goodhart detector) |
| `src/models/pig_jepa/mpc_planner.py` | Risk-aware & thermodynamics-aware latent CEM/MPC planner (`plan_actions`) |
| `src/models/pig_jepa/pig_vjepa2_system.py` | End-to-end `PIGVJEPA2WorldModel` integrating all 4 timescales, rollout comparison & checkpointing |
| `configs/train/pig_jepa_ac.yaml` | Complete YAML config (data, model, optimization, thermodynamic, planner) |
| `app/pig_jepa/dataset.py` | Video-physics stream (Phase 1 $\to$ Phase 2 task shift, Noisy-TV, occlusion) & `.npz` real trajectory loader |
| `app/pig_jepa/train.py` | Full training script with cosine LR/EMA schedules, AMP, CSV logging (all 17 metrics) & checkpoint resume |
| `app/pig_jepa/eval.py` | 6-protocol checkpoint evaluator (clean/occlusion MSE, Fisher/$\rho$, rollout drift, CEM planning, budget) |
| `app/pig_jepa/benchmark.py` | 4-model head-to-head ablation benchmark (`Vanilla V-JEPA 2-AC` vs `Dual-Base StopGrad` vs `PIG w/o Inv` vs `Full PIG-VJEPA2`) |
| `app/pig_jepa/visualize.py` | Publication-grade 4-panel training dashboard & benchmark bar chart generator |
| `tests/test_pig_jepa_integration.py` | 6 end-to-end unit & integration tests covering official warm-start and all 4 timescales |
| `scripts/run_pig_jepa_pipeline.sh` | One-click pipeline (`tests` $\to$ `train` $\to$ `eval` $\to$ `benchmark` $\to$ `visualize`) |

## Quick Start

```bash
# Run the complete one-click pipeline (tests -> train -> eval -> 4-model benchmark -> plots)
bash scripts/run_pig_jepa_pipeline.sh

# Or run individual stages:
python3 tests/test_pig_jepa_integration.py
python3 app/pig_jepa/train.py --config configs/train/pig_jepa_ac.yaml --steps 120
python3 app/pig_jepa/eval.py --ckpt runs/pig_jepa_ac/ckpt_final.pt --out runs/pig_jepa_ac/eval_report.json
python3 app/pig_jepa/benchmark.py --steps 80 --seeds 42 43 --out-dir runs/benchmark
python3 app/pig_jepa/visualize.py --train-csv runs/pig_jepa_ac/train_metrics.csv --out runs/pig_jepa_ac/train_dashboard.png
```
