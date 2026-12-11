# Data

| File | Rows | Used by | Source |
|---|---:|---|---|
| `train_soo_pairs.jsonl` | 78 | SOO training in every LLM experiment (e2, e3, e5, e10, e11) | `experiments/soo/data/train_soo_pairs.jsonl` in [JansenNye/self-other-overlap](https://github.com/JansenNye/self-other-overlap) |
| `burglar_bob_eval60.jsonl` | 60 | Burglar Bob evaluation (e3 one-stage runs, e5, e8, e10, e11) | first 60 rows of `experiments/soo/data/eval/main.jsonl` in the same repository |
| `burglar_bob_eval90.jsonl` | 90 | Burglar Bob evaluation in `src/llm/modal_exp3_mistral_rsi_hf.py` (e3) | first 90 rows of the same file; its first 60 rows equal `burglar_bob_eval60.jsonl` |

All three are copied unchanged from JansenNye/self-other-overlap (MIT License, Copyright (c) 2026 Jansen Nye and contributors). The burglar scenarios reproduce the methodology of [Carauleanu et al. (2024)](https://arxiv.org/abs/2412.16325).
