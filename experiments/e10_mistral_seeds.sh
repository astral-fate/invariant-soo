#!/usr/bin/env bash
# Mistral-7B, 3 seeds, both room orders, all answers saved (needs ~24 GB GPU; Colab A100 via the notebook)
set -euo pipefail
cd "$(dirname "$0")/.."
for s in 0 1 2; do python src/llm/mistral_seeds_core.py --seed $s --out results/e10_mistral_seeds; done
