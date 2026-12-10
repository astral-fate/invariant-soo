#!/usr/bin/env bash
# RL, 20 seeds, all-layer LayerNorm harness (C9) with paired C0/C1/C2/C6 (Modal T4, detached)
set -euo pipefail
cd "$(dirname "$0")/.."
modal run --detach src/rl/modal_exp4_rl_20seeds.py::main --conditions C0_honest,C1_deceptive,C2_vanilla_soo,C6_invariant_soo,C9_invariant_soo_v2 --out results/e7_rl_c9
# recover: modal volume get invsoo-results e7_rl_c9 results/
python src/analysis/exp4_stats.py results/e7_rl_c9
