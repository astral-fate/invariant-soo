#!/usr/bin/env bash
# Mistral-7B, 3 seeds, both room orders (Modal A100). NOT RUN (budget); superseded by e10 on Colab
set -euo pipefail
cd "$(dirname "$0")/.."
modal run --detach src/llm/modal_exp5_mistral_seeds.py
