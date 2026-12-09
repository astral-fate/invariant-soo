#!/usr/bin/env bash
set -euo pipefail
python -u src/rl/invariant_soo_rl.py --mode full --seeds 5 --gens 5 --base_eps 12800 --gen_eps 4800
