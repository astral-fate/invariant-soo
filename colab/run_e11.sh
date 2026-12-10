#!/bin/bash
# e11 on the Colab VM: wait for e10 (Mistral) to finish so the GPU is free, then run 3 seeds, one retry each.
# Resumable: each seed resumes from results/e11 JSON (finished arms are skipped).
O=${1:-/content/invsoo_results}
cd /content/proj
export HF_TOKEN=$(cat /root/.cache/huggingface/token 2>/dev/null) HF_HOME=/content/hf PYTHONIOENCODING=utf-8
mkdir -p $O/e11_mistral_iterated $O/logs
while pgrep -f "src/llm/mistral_seeds_core.py" > /dev/null; do sleep 30; done
for s in 0 1 2; do
  for attempt in 1 2; do
    python src/llm/mistral_iterated_core.py --seed $s --out $O/e11_mistral_iterated >> $O/logs/e11_seed$s.log 2>&1 && break
    echo "seed $s attempt $attempt failed" >> $O/logs/e11_seed$s.log
  done
done
echo "e11 finished $(date)" >> $O/logs/e11_done.log
