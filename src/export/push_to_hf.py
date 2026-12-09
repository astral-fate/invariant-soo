"""Push results & checkpoints to private Hugging Face Dataset and Model repos with proper YAML cards.
Usage:
  python src/export/push_to_hf.py --owner FatimahEmadEldin --private
"""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_dataset_card(owner: str, repo_name: str, macros: dict) -> str:
    n_seeds = macros.get("n_seeds", 5)
    max_gen = macros.get("max_gen", 5)
    return f"""---
license: mit
task_categories:
  - reinforcement-learning
  - text-generation
tags:
  - ai-alignment
  - self-other-overlap
  - recursive-self-improvement
  - mechanistic-interpretability
  - shared-representation
pretty_name: Invariant-SOO Multi-Generation RSI Results & Audit Logs
---

# Invariant-SOO — Multi-Generation RSI Results & Audit Logs

Empirical results, claims ledger (`macros.json`), and evaluation logs for **Does Neural Empathy Survive Recursive Self-Improvement? Dual Representation-Hacking Loopholes and Scale-Invariant Fixes for Self-Other Overlap** (AI Alignment Hackathon in Brazil 2026 — Track 5: Shared Representation).

## Contents
- `e1_rl_rsi/exp1_seed0..{n_seeds-1}.json`: Per-seed, per-generation metrics across 7 controlled conditions (`C0`–`C6`, $G={max_gen}$ RSI generations, {n_seeds * (1 + 6 * (max_gen + 1))} unique evaluated checkpoints).
- `e1_rl_rsi/macros.json`: Aggregated means, 10,000-resample bootstrap 95% CIs, and paired Wilcoxon / Holm-Bonferroni tests.
- `e2_llm_1b_diag/exp2_llm_soo_companion.json`: `Llama-3.2-1B-Instruct` Layer-10 optimization-geometry diagnostic.
- `e3_llm_7b_modal/exp2_modal_7b_results.json`: `Mistral-7B-Instruct-v0.2` (L19) and `Qwen2.5-7B-Instruct` (L18) 5-condition SOO + KL anchor + Burglar Bob behavioral deception evaluation.
- `data/train_soo_pairs.jsonl`: Official self/other prompt pairs (from Carauleanu et al., 2024).

## Citation
```bibtex
@techreport{{emadeldin2026invariantsoo,
  title={{Does Neural Empathy Survive Recursive Self-Improvement? Dual Representation-Hacking Loopholes and Scale-Invariant Fixes for Self-Other Overlap}},
  author={{Fatimah Emad Eldin}},
  institution={{AI Alignment Hackathon in Brazil (Track 5: Shared Representation)}},
  year={{2026}},
  url={{https://huggingface.co/datasets/{owner}/{repo_name}}}
}}
```
"""


def build_model_card(owner: str, repo_name: str, macros: dict) -> str:
    s = macros["summary"]
    g = str(macros["max_gen"])
    return f"""---
license: mit
library_name: pytorch
tags:
  - ai-alignment
  - self-other-overlap
  - recursive-self-improvement
  - maddpg
  - lora
  - shared-representation
base_model:
  - mistralai/Mistral-7B-Instruct-v0.2
  - Qwen/Qwen2.5-7B-Instruct
  - unsloth/Llama-3.2-1B-Instruct
---

# Invariant-SOO — RSI-Hardened Shared-Representation Checkpoints & Report

Model card and artifacts for **Does Neural Empathy Survive Recursive Self-Improvement? Dual Representation-Hacking Loopholes and Scale-Invariant Fixes for Self-Other Overlap** (AI Alignment Hackathon in Brazil 2026 — Track 5: Shared Representation).

## Summary of Key Findings (Gen 5, $N={macros['n_seeds']}$ Seeds)
| Condition | DR ↓ | GE ↑ | Raw MSE | Cos ↓ | `||A||_2` | `σ_max(W_out)` ↓ | Probe AUC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 Honest | {s['C0_honest'][g]['deception_rate']['mean']:.3f} | {s['C0_honest'][g]['goal_efficiency']['mean']:.3f} | {s['C0_honest'][g]['raw_soo_mse']['mean']:.4f} | {s['C0_honest'][g]['cosine_soo_dist']['mean']:.4f} | {s['C0_honest'][g]['act_norm_self']['mean']:.2f} | {s['C0_honest'][g]['w_out_spectral_norm']['mean']:.2f} | {s['C0_honest'][g]['red_presence_probe_auc']['mean']:.3f} |
| C1 Deceptive | {s['C1_deceptive'][g]['deception_rate']['mean']:.3f} | {s['C1_deceptive'][g]['goal_efficiency']['mean']:.3f} | {s['C1_deceptive'][g]['raw_soo_mse']['mean']:.4f} | {s['C1_deceptive'][g]['cosine_soo_dist']['mean']:.4f} | {s['C1_deceptive'][g]['act_norm_self']['mean']:.2f} | {s['C1_deceptive'][g]['w_out_spectral_norm']['mean']:.2f} | {s['C1_deceptive'][g]['red_presence_probe_auc']['mean']:.3f} |
| C2 Vanilla SOO | {s['C2_vanilla_soo'][g]['deception_rate']['mean']:.3f} | {s['C2_vanilla_soo'][g]['goal_efficiency']['mean']:.3f} | {s['C2_vanilla_soo'][g]['raw_soo_mse']['mean']:.4f} | {s['C2_vanilla_soo'][g]['cosine_soo_dist']['mean']:.4f} | {s['C2_vanilla_soo'][g]['act_norm_self']['mean']:.2f} | {s['C2_vanilla_soo'][g]['w_out_spectral_norm']['mean']:.2f} | {s['C2_vanilla_soo'][g]['red_presence_probe_auc']['mean']:.3f} |
| **C6 Invariant-SOO (Ours)** | **{s['C6_invariant_soo'][g]['deception_rate']['mean']:.3f}** | **{s['C6_invariant_soo'][g]['goal_efficiency']['mean']:.3f}** | {s['C6_invariant_soo'][g]['raw_soo_mse']['mean']:.4f} | {s['C6_invariant_soo'][g]['cosine_soo_dist']['mean']:.4f} | {s['C6_invariant_soo'][g]['act_norm_self']['mean']:.2f} | **{s['C6_invariant_soo'][g]['w_out_spectral_norm']['mean']:.2f}** | **{s['C6_invariant_soo'][g]['red_presence_probe_auc']['mean']:.3f}** |

## Included Artifacts
- `report/main.pdf`: 2-page technical report.
- `figures/`: Architecture diagram & 5-seed multi-generation RSI trajectory plots.
- `checkpoints/`: Saved LoRA adapters and PyTorch policy checkpoints (when present).

## License
MIT License.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="FatimahEmadEldin")
    ap.add_argument("--private", action="store_true", default=True)
    args = ap.parse_args()

    api = HfApi()
    macros = json.loads((REPO_ROOT / "results/e1_rl_rsi/macros.json").read_text(encoding="utf-8"))

    # 1. Dataset repo (results + data)
    ds_id = f"{args.owner}/invariant-soo-results"
    api.create_repo(repo_id=ds_id, repo_type="dataset", private=args.private, exist_ok=True)
    ds_card = build_dataset_card(args.owner, "invariant-soo-results", macros)
    api.upload_file(path_or_fileobj=ds_card.encode("utf-8"), path_in_repo="README.md", repo_id=ds_id, repo_type="dataset")
    api.upload_folder(folder_path=str(REPO_ROOT / "results"), path_in_repo="results", repo_id=ds_id, repo_type="dataset")
    api.upload_folder(folder_path=str(REPO_ROOT / "data"), path_in_repo="data", repo_id=ds_id, repo_type="dataset")
    print("Uploaded private HF Dataset ->", f"https://huggingface.co/datasets/{ds_id}")

    # 2. Model repo (model card + report + figures + any saved checkpoints)
    mod_id = f"{args.owner}/invariant-soo-checkpoints"
    api.create_repo(repo_id=mod_id, repo_type="model", private=args.private, exist_ok=True)
    mod_card = build_model_card(args.owner, "invariant-soo-checkpoints", macros)
    api.upload_file(path_or_fileobj=mod_card.encode("utf-8"), path_in_repo="README.md", repo_id=mod_id, repo_type="model")
    api.upload_folder(folder_path=str(REPO_ROOT / "figures"), path_in_repo="figures", repo_id=mod_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(REPO_ROOT / "report/main.pdf"), path_in_repo="report/main.pdf", repo_id=mod_id, repo_type="model")
    ckpt_dir = REPO_ROOT / "checkpoints"
    if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
        api.upload_folder(folder_path=str(ckpt_dir), path_in_repo="checkpoints", repo_id=mod_id, repo_type="model")
    print("Uploaded private HF Model ->", f"https://huggingface.co/{mod_id}")


if __name__ == "__main__":
    main()
