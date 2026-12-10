#!/usr/bin/env bash
# RL, 20 seeds, all 12 arms, reseeded per arm, probe v2, one pre-declared Holm family. Runs on any CUDA box; on Colab use colab/InvariantSOO_e9_e10.ipynb
set -euo pipefail
cd "$(dirname "$0")/.."
python colab/run_all.py --out results_colab --rl_seeds 0-19 --rl_workers "${RL_WORKERS:-4}" --mistral_seeds ""
cp results_colab/e9_rl_full/*.json results/e9_rl_full/ 2>/dev/null || true
python src/analysis/exp9_stats.py results/e9_rl_full
