#!/usr/bin/env bash
# Burglar Bob room-order check on base Mistral-7B (local, 4-bit, 6 GB GPU; HF_HOME on D:)
set -euo pipefail
cd "$(dirname "$0")/.."
python src/llm/local_burglar_order_check.py
