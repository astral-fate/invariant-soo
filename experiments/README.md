# Experiments index

Every script maps to the folder of the same name in `results/`, and to the experiment names used in the paper. Each one writes every finished unit (seed, arm or model) to disk as it finishes, and is safe to rerun. Cloud runs also write to persistent storage (a Modal Volume, or Google Drive plus the Hugging Face dataset).

| Script | What it runs | Hardware | Outputs | Cost | Used in paper |
|---|---|---|---|---|---|
| `e1_rl_rsi.sh` | RL, 5 seeds, 7 arms (C0–C6), 5 self-training rounds | Local RTX 2060 | `results/e1_rl_rsi/` | $0 | superseded by e4 |
| `e2_llm_1b_diag.sh` | Llama-3.2-1B layer-10 geometry diagnostic | Local RTX 2060 | `results/e2_llm_1b_diag/` | $0 | no |
| `e3_llm_7b_modal.sh` | Mistral-7B and Qwen2.5-7B, 5 arms, one run each, Burglar Bob | Modal 2×A100 | `results/e3_llm_7b_modal/` | ~$0.80 | superseded by e10 (kept) |
| `e4_rl_20seeds.sh` | RL, 20 seeds, arms C0–C8 (including the two lock ablations) | Modal T4 ×20 | `results/e4_rl_20seeds/` | ~$2 | superseded by e9 (kept) |
| `e5_mistral_seeds_modal.sh` | Mistral 3 seeds, Modal version | Modal A100 | — | not run | replaced by e10 |
| `e6_rescaling_demo.sh` | Zero-training weight rescaling vs the overlap score | Local | `results/e6_rescaling_demo/` | $0 | §2, §3 |
| `e7_rl_c9.sh` | RL, 20 seeds, all-layer harness (C9) + paired reference arms | Modal T4 ×20 | `results/e7_rl_c9/` | ~$2.2 | superseded by e9 (kept) |
| `e8_burglar_order_check.sh` | Base Mistral-7B with the two rooms swapped | Local, 4-bit | `results/e8_burglar_order_check/` | $0 | superseded by e10, which runs both orders (kept) |
| `e9_rl_full.sh` | RL, 20 seeds, all 12 arms (adds: no-gain-lock and locks-only controls, symmetric score), reseeded per arm, red-position probe, one pre-declared Holm family | Colab A100 (CLI) | `results/e9_rl_full/` (+ every checkpoint on HF) | shared Colab run, 32 CU in total for e9–e11 | Table 1, Fig. 1 |
| `e10_mistral_seeds.sh` | Mistral-7B, 3 seeds, both room orders, all answers saved | Colab A100 (CLI) | `results/e10_mistral_seeds/` (+ LoRA adapters on HF) | shared Colab run | Table 2 |
| [e11_mistral_iterated.sh](e11_mistral_iterated.sh) | Mistral-7B, 3 rounds of iterated self-training (SOO + self-distillation, LoRA carried over), 3 seeds; arms: unlocked cosine, e10 harness, harness + size lock on the real activations | Colab A100 (CLI) | `results/e11_mistral_iterated/` (JSON per round with every answer; LoRA adapter per arm and round on HF) | shared Colab run | Table 3 |
| `analyze_and_build.sh` | All stats → `report/numbers20.tex` → figures → `report/main.pdf` | Local CPU + TeX | `results/*/stats_summary.*`, `figures/`, `report/` | $0 | — |

The Colab path for e9, e10 and e11 is driven from this PC with the Colab CLI: `python colab/colab_launch.py` (A100, background run; `--smoke --gpu T4` first), then `python colab/colab_watch.py --recover`, which pulls each finished file to `results_colab/` and `results/`, backs up to the HF dataset, posts Discord alerts (`colab/notify.py`, webhook in `~/.discord_webhook`) and reopens a dropped session. Every finished arm is a file, so relaunches resume. Browser fallback: `colab/InvariantSOO_e9_e10.ipynb`.
