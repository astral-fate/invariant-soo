#!/usr/bin/env bash
# Zero-training rescaling demo: function-preserving weight rescaling vs raw MSE / cosine score (local, CPU or GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
python src/rl/rescaling_demo.py
