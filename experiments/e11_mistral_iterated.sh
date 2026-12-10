#!/bin/bash
# e11: Mistral-7B under iterated self-training (3 rounds, LoRA carried over, self-distillation on own answers),
# arms: unlocked cosine (I3), e10 harness (I4), harness + size lock on real activations (I5). 3 seeds.
# Needs a ~24 GB+ GPU. Resumable per arm; adapters saved per round. On Colab it runs via colab/run_e11.sh.
set -e
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  python src/llm/mistral_iterated_core.py --seed $s --out results/e11_mistral_iterated
done
