# Experiments Index

Every experiment maps 1-to-1 to a matching folder in `results/`. All runs append results to disk per seed/model and are safe to rerun.

| Script | Experiment | Hardware / Cloud | Outputs | Approx. Cost |
|---|---|---|---|---|
| `e1_rl_rsi.sh` | 7-condition × 5-seed × 5-gen MADDPG Physical Deception RSI (185 unique checkpoints) | Local RTX 2060 (6 GB) | `results/e1_rl_rsi/exp1_seed*.json` | `$0.00` |
| `e2_llm_1b_diag.sh` | `Llama-3.2-1B-Instruct` Layer-10 `o_proj` optimization-geometry diagnostic (4 conditions) | Local RTX 2060 (6 GB) | `results/e2_llm_1b_diag/exp2_llm_soo_companion.json` | `$0.00` |
| `e3_llm_7b_modal.sh` | `Mistral-7B-Instruct-v0.2` (L19) & `Qwen2.5-7B-Instruct` (L18) 5-condition SOO + KL anchor + Burglar Bob DR | Modal `2× A100-40GB` | `results/e3_llm_7b_modal/exp2_modal_7b_results.json` | `~$0.80` |
| `analyze_and_build.sh` | Rebuilds `macros.json`, `figures/fig1_rsi_trajectories.{pdf,png}`, `report/numbers.tex`, and `report/main.pdf` | Local CPU + TeX Live | `results/e1_rl_rsi/macros.json`, `figures/`, `report/main.pdf` | `$0.00` |
