#!/usr/bin/env bash
set -euo pipefail

# One-click end-to-end verification, training, evaluation, benchmarking & plotting
# for Physical-Monism PIG-VJEPA2 (built on Meta's official V-JEPA 2 repository).

echo "=== [1/5] Running Integration & Unit Tests ==="
python3 tests/test_pig_jepa_integration.py

echo "=== [2/5] Training Physical-Monism PIG-VJEPA2 ==="
python3 app/pig_jepa/train.py --config configs/train/pig_jepa_ac.yaml --steps 120 --folder runs/pig_jepa_ac

echo "=== [3/5] Evaluating Checkpoint (Occlusion + Rollout + MPC Planning) ==="
python3 app/pig_jepa/eval.py --ckpt runs/pig_jepa_ac/ckpt_final.pt --out runs/pig_jepa_ac/eval_report.json

echo "=== [4/5] Running 4-Model Ablation Benchmark ==="
python3 app/pig_jepa/benchmark.py --steps 80 --seeds 42 43 --out-dir runs/benchmark

echo "=== [5/5] Generating Diagnostic & Benchmark Plots ==="
python3 app/pig_jepa/visualize.py --train-csv runs/pig_jepa_ac/train_metrics.csv --out runs/pig_jepa_ac/train_dashboard.png
python3 app/pig_jepa/visualize.py --bench-csv runs/benchmark/benchmark_results.csv --out runs/benchmark/bench_chart.png

echo "=== ALL PIPELINE STAGES COMPLETED ==="
