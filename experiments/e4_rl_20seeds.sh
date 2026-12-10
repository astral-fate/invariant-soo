#!/usr/bin/env bash
# RL, 20 seeds, arms C0-C8 (Modal T4, detached; each seed is written to the Modal Volume invsoo-results)
set -euo pipefail
cd "$(dirname "$0")/.."
modal run --detach src/rl/modal_exp4_rl_20seeds.py::main --out results/e4_rl_20seeds
# recover: modal volume get invsoo-results e4_rl_20seeds results/
python src/analysis/exp4_stats.py results/e4_rl_20seeds
