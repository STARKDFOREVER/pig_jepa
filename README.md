# PIG-JEPA: 物理一元论与实用信息增益驱动的四时间尺度世界模型

**Physical-Monism Pragmatic Information Gain JEPA (PIG-JEPA)** 是一套以**物理一元论（Physical Monism）**、**实用信息增益（Pragmatic Information Gain, PIG）**、**四时间尺度奇异摄动解耦**与**非平衡热力学约束**为核心的新型世界模型框架。

本项目在底层视频编码与动作条件预测骨干上兼容并复用 Meta 官方 `V-JEPA 2 / V-JEPA 2-AC`，在其之上对**物理流形组织、快环动力学反演融合、任务自适应度量门控、惊喜门控在线可塑性、热力学预算与双重证伪元演化、以及潜空间风险感知规划**进行了系统性重构。

## 核心创新与设计理念

标准 JEPA（如 I-JEPA / V-JEPA 2）聚焦于被动表征预测，在面向开放世界具身智能体时存在四个根本瓶颈：任务与物理表征割裂、多层耦合闭环震荡、面对无关高熵噪声（Noisy-TV）或任务突变时特征选择失效、以及缺乏遮挡鲁棒性与热力学生存约束。**PIG-JEPA** 围绕以下四大理论支柱给出统一解法：

### 1. 物理一元论（Physical Monism）

* **拒绝将“任务底座”与“物理底座”拆分**：所有任务均内生于同一统一物理流形 $\mathcal{Z}_k$ 上的势能场 $U_\tau$，而非独立构建脱离物理规律的任务表征空间。

* 物理状态通过解耦的多槽位适配器 `PhysicalSlotAdapter` 组织为统一物理流形 $\mathbf{z} \in \mathbb{R}^{T \times M \times d_s}$；具体任务仅诱导流形上的**局部黎曼度量收缩算子**：

  $$
  \Pi_\tau(\mathbf{z}; \mathbf{w}_\tau) = \mathbf{w}_\tau \odot \mathbf{z}, \quad \mathbf{w}_\tau \in [0, 1]^M
  $$

* 消除了双底座架构中的表征漂移与跨任务切换盲区，同时通过消融模式 `dual_base_stopgrad_ablation` 直接验证一元论相对于“硬截断双底座”的统计优势。

### 2. 实用信息增益（PIG）双信号门控与 Noisy-TV 免疫

* **活跃槽位（Active Slots）**：依据分布式价值头 `DistributionalValueHead` 对门控权重的有益梯度敏感度，在热力学能量影子价格 $\lambda_E$ 约束下动态剪枝冗余维度。

* **休眠槽位（Dormant Slots）**：被剪枝至 $w_m \approx 0$ 的槽位反向传播梯度消失；`DualSignalPIGGate` 引入**无梯度影子探针（Shadow-Probe Adjusted-**$R^2$**）**，持续评估各休眠物理槽位对提纯后系统性价值残差 $\tilde{e}_t$ 的实用解释力（Value of Information）。

* **天然免疫 Noisy-TV**：高熵随机噪声源虽然不可预测，但对降低任务价值残差毫无贡献（$\text{Adjusted-}R^2 \le 0$），因此不会被误招募；而当任务切换导致原本休眠的物理因子突然变得关键时，该槽位会被迅速唤醒。

### 3. 四时间尺度奇异摄动解耦（$\tau_{\text{inv}} \ll \tau_{\text{gate}} \ll \tau_{\text{phys}} \ll \tau_{\text{meta}}$）

为破解“动力学预测—特征门控—物理表征学习—元结构演化”耦合闭环的发散风险，系统严格按四个分离的时间尺度运行：

| 时间尺度 | 核心模块 | 职责与机制 |
| ----- | ----- | ----- |
| **快环** $\tau_{\text{inv}}$ | `FastLoopDynamicsInversion` | 基于对角 Gauss-Newton / Levenberg-Marquardt 的动力学即融合（Dynamics-as-Fusion）在线状态反演；结合认知不确定性调制动力学先验精度与 Cauchy 鲁棒核，在视觉重度遮挡时自动降低视觉权重并输出 Joint Fisher 迹与收缩率 $\hat{\rho}$。 |
| **中环** $\tau_{\text{gate}}$ | `DualSignalPIGGate` + `DistributionalValueHead` | 以 `gate_interval` 周期更新局部度量门控 $\mathbf{w}_\tau$，并基于集成价值头分离认知不确定性（Epistemic）与偶然不确定性（Aleatoric）。 |
| **慢环** $\tau_{\text{phys}}$ | `EpistemicVisionTransformerPredictorAC` + `SurpriseGatedPlasticityController` | 以 `phys_interval` 周期执行多头动作条件潜空间预测与物理槽位重构；引入**惊喜门控可塑性** $\gamma_{\text{plast}}(t)$，仅在系统性残差高且门控增益充分时允许任务信号微调物理流形，防止灾难性遗忘。 |
| **超慢环** $\tau_{\text{meta}}$ | `ThermodynamicBudgetMonitor` + `DualFalsificationEngine` | 持续追踪非平衡热力学预算 $B(t) > 0$，低能量时自动节流快环反演步数；以 `meta_interval` 周期执行**双重证伪**：认知证伪 $\Phi_{\text{epistemic}} \to \mathcal{U}_{\text{epi}}$（重构坍塌/闲置物理槽位），生存与 Goodhart 证伪 $\Phi_{\text{viability}} \to \mathcal{U}_{\text{val}}$（重校准能量影子价格 $\lambda_E$ 与风险厌恶系数 $\beta_{\text{epi}}$）。 |

### 4. 风险与热力学感知的潜空间规划（Latent CEM/MPC）

* `PIGLatentMPCPlanner` 直接在度量投影后的物理流形 $\Pi_\tau(\hat{\mathbf{z}}; \mathbf{w}_\tau)$ 上执行连续动作交叉熵规划（CEM），联合优化任务目标（或目标槽位距离）、认知不确定性惩罚与动作能耗：

  $$
  \mathbf{a}^* = \arg\max_{\mathbf{a}} \; \mathbb{E}\Big[ J_{k,\tau}(\hat{\mathbf{z}}(\mathbf{a})) - \beta_{\text{epi}}\,\sigma^2_{\text{epi}}(\mathbf{a}) - \beta_E \Vert{}\mathbf{a}\Vert{}^2 \Big]
  $$

## 与原生 V-JEPA 2-AC 的核心架构对比

| 能力维度 | 原生 V-JEPA 2-AC | **PIG-JEPA（本项目）** |
| ----- | ----- | ----- |
| 物理表征与任务关系 | 静态冻结编码器 + 外接下游探针/规划 | **物理一元论统一流形 + 任务内生局部黎曼度量** $\mathbf{w}_\tau \odot \mathbf{z}$ |
| 预测器不确定性 | 单点确定性预测 | **集成多头 `EpistemicVisionTransformerPredictorAC`（认知 + 偶然方差分离）** |
| 多模态融合与抗遮挡 | 前向开环编码，遮挡易漂移 | **Gauss-Newton/LM 快环反演 + Cauchy 鲁棒加权 + Fisher/**$\hat{\rho}$ **收缩诊断** |
| 特征选择与任务切换 | 无自适应剪枝/招募机制 | **PIG 双信号门控（活跃梯度剪枝 + 休眠影子探针招募，免疫 Noisy-TV）** |
| 闭环更新稳定性 | 无时间尺度隔离 | **四时间尺度奇异摄动解耦 + 惊喜门控可塑性** $\gamma_{\text{plast}}(t)$ |
| 资源与元演化机制 | 无能耗约束与证伪机制 | **热力学预算** $B(t)$ **动态节流 + 双重证伪（**$\Phi_{\text{epistemic}}, \Phi_{\text{viability}}$ **/ Goodhart 检测）** |
| 官方权重兼容性 | — | **100% 兼容官方 `VisionTransformer` 与 `VisionTransformerPredictorAC` 权重热启动** |

## 核心目录与模块清单

```
pig_jepa/
├── src/models/pig_jepa/                 # PIG-JEPA 核心理论与神经网络模块
│   ├── physical_slots.py                # 统一物理流形槽位适配器、多模态解码、去相关与槽位重构 (U_epi)
│   ├── epistemic_ac_predictor.py        # 继承官方 V-JEPA 2-AC 的认知/偶然不确定性集成预测器
│   ├── fast_loop_inversion.py           # 对角 Gauss-Newton/LM 快环反演、Cauchy 抗遮挡、Fisher 迹与收缩率
│   ├── pig_gate_and_plasticity.py       # PIG 双信号度量门控、分布式集成价值头、惊喜门控可塑性控制器
│   ├── thermodynamic_meta.py            # 热力学预算监控 B(t)、动态算力节流、双重证伪引擎与 Goodhart 检测
│   ├── mpc_planner.py                     # 风险与能耗感知的潜空间 CEM/MPC 规划器
│   └── pig_vjepa2_system.py             # 端到端四时间尺度系统 PIGVJEPA2WorldModel 及检查点管理
├── configs/train/pig_jepa_ac.yaml       # 全参数 YAML 配置（数据、模型、优化、热力学、规划器）
├── app/pig_jepa/
│   ├── dataset.py                       # 物理视频流（含 Phase 1→2 任务突变、Noisy-TV、遮挡）与 .npz 轨迹加载器
│   ├── train.py                         # 生产级训练脚本（余弦 LR/EMA、AMP、17 项指标 CSV 日志、断点续训）
│   ├── eval.py                          # 6 协议综合评测脚本（清净/遮挡 MSE、Fisher/rho、开闭环漂移、CEM 规划、预算）
│   ├── benchmark.py                     # 4 模型同种子消融基准套件（输出 CSV、Markdown 对比表与柱状图）
│   └── visualize.py                     # 四联训练诊断仪表盘与消融对比柱状图生成器
├── tests/test_pig_jepa_integration.py   # 6 项端到端单元与集成测试（覆盖官方权重热启动与全部四时间尺度）
├── scripts/run_pig_jepa_pipeline.sh     # 一键全流程脚本（测试 → 训练 → 评测 → 消融基准 → 可视化）
└── README_VJEPA2_UPSTREAM.md            # 上游 Meta V-JEPA 2 原始说明文档备份
```

## 快速开始

### 1. 克隆仓库与安装依赖

```bash
git clone https://github.com/STARKDFOREVER/pig_jepa.git
cd pig_jepa
pip install torch torchvision numpy scipy matplotlib pyyaml timm einops
```

### 2. 一键运行完整流水线（测试 → 训练 → 评测 → 4 模型消融 → 绘图）

```bash
bash scripts/run_pig_jepa_pipeline.sh
```

运行完成后将在 `runs/` 下生成：

* `runs/pig_jepa_ac/ckpt_final.pt` 与 `train_metrics.csv`（完整 17 项四时间尺度在线指标）
* `runs/pig_jepa_ac/eval_report.json`（6 协议综合评测报告）
* `runs/pig_jepa_ac/train_dashboard.png`（价值误差、收缩率 $\hat{\rho}$、惊喜可塑性、活跃槽位数、热力学预算 $B(t)$ 四联图）
* `runs/benchmark/benchmark_summary.md`、`benchmark_results.csv` 与 `bench_chart.png`

### 3. 分阶段独立运行

```bash
# 1) 集成测试（验证官方 V-JEPA 2-AC 热启动、PIG 门控、Noisy-TV 免疫、快环反演、热力学与双重证伪、CEM 规划）
python3 tests/test_pig_jepa_integration.py

# 2) YAML 驱动训练（支持 CLI 覆盖步数、batch size 与设备）
python3 app/pig_jepa/train.py --config configs/train/pig_jepa_ac.yaml --steps 120 --device auto

# 3) 检查点综合评测
python3 app/pig_jepa/eval.py --ckpt runs/pig_jepa_ac/ckpt_final.pt --out runs/pig_jepa_ac/eval_report.json

# 4) 4 模型消融对比基准
python3 app/pig_jepa/benchmark.py --steps 80 --seeds 42 43 --out-dir runs/benchmark

# 5) 绘制训练诊断面板与消融对比图
python3 app/pig_jepa/visualize.py --train-csv runs/pig_jepa_ac/train_metrics.csv --out runs/pig_jepa_ac/train_dashboard.png
python3 app/pig_jepa/visualize.py --bench-csv runs/benchmark/benchmark_results.csv --out runs/benchmark/bench_chart.png
```

### 4. Python API 最小调用与官方权重热启动

```python
import torch
from src.models.pig_jepa import PIGVJEPA2Config, PIGVJEPA2WorldModel, ThermodynamicConfig

cfg = PIGVJEPA2Config(img_size=(64, 64), num_frames=4, num_slots=6, slot_dim=32, inv_steps=3)
thermo_cfg = ThermodynamicConfig(initial_budget=100.0, warning_budget=35.0, critical_budget=15.0)
model = PIGVJEPA2WorldModel(cfg, thermo_cfg=thermo_cfg)

# 可选：加载官方 Meta V-JEPA 2 / V-JEPA 2-AC 预训练权重热启动
# model.load_official_vjepa2_weights(encoder_ckpt="path/to/vit.pt", ac_predictor_ckpt="path/to/ac_pred.pt")

opt_phys = torch.optim.AdamW(model.physical_parameters(), lr=cfg.lr_phys)
opt_val = torch.optim.AdamW(model.value_parameters(), lr=cfg.lr_value)

# 单步四时间尺度在线更新
metrics = model.step_online(video, actions, states, target_values, opt_phys, opt_val, step=0)

# 风险与热力学感知潜空间 CEM 规划
best_actions, plan_info = model.plan_actions(video, states)
```

## 4 模型消融实验设计（`app/pig_jepa/benchmark.py`）

为严格验证每一项理论改进的独立贡献，基准套件在相同随机种子与物理视频流（含 Phase 1 $\to$ Phase 2 任务突变、Noisy-TV 干扰与随机视觉遮挡）下对以下 4 个变体进行对照评估：

1. **`Vanilla_VJEPA2_AC`**：官方 `VisionTransformer + VisionTransformerPredictorAC` 基线（无 PIG 门控、无快环反演、单头预测）。
2. **`DualBase_StopGrad`**：双底座硬截断消融（阻断任务误差对物理流形的惊喜门控可塑性），用于验证物理一元论的必要性。
3. **`PIG_No_Inversion`**：保留 PIG 门控与惊喜可塑性，但关闭快环 Gauss-Newton/Cauchy 反演，用于验证闭环收缩与抗遮挡贡献。
4. **`Full_PIG_VJEPA2`**：完整的四时间尺度物理一元论 PIG-JEPA 系统。

## 上游骨干与开源协议

本项目的底层视频编码器（`src/models/vision_transformer.py`）与动作条件预测器基类（`src/models/ac_predictor.py`）基于 Meta AI 开源的 [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) 构建，原始项目说明已保留于 `README_VJEPA2_UPSTREAM.md`。本项目沿用仓库原有开源协议。
