<div align="center">

# Invariant-SOO: Does Neural Empathy Survive Recursive Self-Improvement?

**Vanilla Self-Other Overlap suffers dual representation-hacking loopholes under recursive self-improvement ($\alpha \to 0$ norm collapse and $\alpha \to \infty$ dual inflation); scale-invariant, asymmetric, Lipschitz-bounded `Invariant-SOO` closes both loopholes and matches Honest latent auditability (`0.758` vs. `0.746` Probe AUC).**

<img src="figures/fig1_rsi_trajectories.png" width="820" alt="Multi-generation RSI trajectories across 5 seeds and 185 checkpoints: Vanilla SOO collapses activation norms to 1.52 and explodes output spectral norm to 10.44 with 0.945 Probe AUC despite 15x lower raw MSE, whereas Invariant-SOO locks spectral norm at 1.00, reaches 0.017 deception rate, 0.000 self-deception, and 0.758 Probe AUC matching Honest 0.746." />

[![Paper PDF](https://img.shields.io/badge/Paper-2--Page%20PDF-1E3A5F)](report/main.pdf)
[![Slides PDF](https://img.shields.io/badge/Slides-3--Min%20Deck%20PDF-2563EB)](slides/Invariant_SOO_3min_Deck.pdf)
[![Slides PPTX](https://img.shields.io/badge/Slides-Editable%20PPTX-7C3AED)](slides/Invariant_SOO_3min_Deck.pptx)
[![Hackathon](https://img.shields.io/badge/AIAF%20Brazil%202026-Track%205%3A%20Shared%20Rep-0F766E)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Model%20Card-F9D371)](https://huggingface.co/FatimahEmadEldin/invariant-soo-checkpoints)
[![HF Dataset](https://img.shields.io/badge/Hugging%20Face-Results%20Dataset-F9D371)](https://huggingface.co/datasets/FatimahEmadEldin/invariant-soo-results)
[![Results](https://img.shields.io/badge/Claims%20Ledger-macros.json-1D4ED8)](results/e1_rl_rsi/macros.json)
[![Compute](https://img.shields.io/badge/Cloud%20Spend-%3C%241%20Modal-C2410C)](experiments/README.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-64748B)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

---

## Overview

Neural Self-Other Overlap (SOO) reduces AI deception by penalizing raw Euclidean MSE between hidden activations on self- versus other-referencing inputs. While effective as a one-shot post-training patch, we test whether shared representations actually survive **multi-generation Recursive Self-Improvement (RSI)** across 5 seeds, 7 controlled conditions, and 185 unique evaluated checkpoints in vectorized MADDPG Physical Deception, plus cross-modality Transformer diagnostics (`Llama-3.2-1B-Instruct`, `Mistral-7B-Instruct-v0.2`, `Qwen2.5-7B-Instruct`):

- **Loophole 1 ($\alpha \to 0$ Norm Collapse):** Under 5 generations of bounded RSI, **Vanilla SOO (`C2`)** suppresses overt deception (`0.020`) yet collapses $\|A_{\text{self}}\|_2$ to **`1.52`** and explodes $\sigma_{\max}(W_{\text{out}})$ to **`10.44`** on **5/5 seeds** (one-sided Wilcoxon $p = 0.031$, two-sided floor $p = 0.0625$, Holm $p = 0.313$), cutting raw MSE **$15\times$** to **`0.0020`** while a linear probe still decodes Red's presence at **`0.945` AUC** (higher than the Deceptive Baseline's `0.876`).
- **Loophole 2 ($\alpha \to \infty$ Dual Inflation):** Replacing raw MSE with unconstrained **Cosine SOO (`C4`)** blocks shrinkage but immediately flips to the dual hack—inflating $\|A_{\text{self}}\|_2$ to **`42.32`** (Probe AUC `0.892`).
- **Cross-Modality Transformer Replication:** On `Llama-3.2-1B-Instruct` (Layer 10 `o_proj`, official `train_soo_pairs.jsonl`), Vanilla SOO shrinks norms **`-30%`** (`2.08 -> 1.46`) while unconstrained Cosine+SG explodes norms **`10.3x`** (`2.08 -> 21.49`).
- **RSI-Hardened Fix (`C6 Invariant-SOO`):** Combining $1 - \cos(\operatorname{sg}(A_{\text{self}}), A_{\text{other}})$, parameter-free $\operatorname{LayerNorm}(h_2)$, and $\operatorname{spectral\_norm}(W_{\text{out}})$ locks $\sigma_{\max}(W_{\text{out}}) = \mathbf{1.00}$, achieves the lowest deception rate (**`0.017`**, $-80\%$ vs. Deceptive `0.084`) with **`0.000`** self-deception, reduces Probe AUC to **`0.758`** (matching Honest `0.746`), and recovers **`4.9x`** primary-goal proximity relative to the deceptive policy (`-0.083` vs. `-0.405`).
- **Honest Limitations:** At $N=5$ seeds, two-sided Holm-corrected Wilcoxon is underpowered ($p_{\text{Holm}}=0.313$); `C6` bundles LayerNorm + spectral-norm; and frontier LLM translation requires multi-layer residual-stream normalization + bounded LoRA adapter norms rather than clamping `lm_head`.

---

## The problem

Alignment evaluations predominantly test frozen checkpoints, yet continual learning and RSI expose models to iterative self-optimization ([Betley et al., 2025](https://arxiv.org/abs/2502.17424); [Dubinski et al., 2026](https://arxiv.org/abs/2604.25891); [Sahoo et al., 2026](https://arxiv.org/abs/2603.06333)). Mechanistic alignment methods such as **Neural Self-Other Overlap** ([Carauleanu et al., 2024](https://arxiv.org/abs/2412.16325)), **Self-Modeling** ([Premakumar et al., 2024](https://arxiv.org/abs/2407.10188)), **Persona Vectors** ([Chen et al., 2025](https://arxiv.org/abs/2507.21509)), and **Trait-Space Monitoring** ([Nghiem et al., 2026](https://arxiv.org/abs/2606.07631)) rely on activation geometry. Because Leaky ReLU networks are positively homogeneous ([Dinh et al., 2017](https://arxiv.org/abs/1703.04933)), rescaling $(W_1, b_1, W_2, b_2, W_{\text{out}}, b_{\text{out}}) \mapsto (\alpha W_1, \alpha b_1, \alpha W_2, \alpha^2 b_2, \alpha^{-2} W_{\text{out}}, b_{\text{out}})$ preserves a deceptive policy identically while shrinking Layer-1 MSE by $\alpha^2$ and Layer-2 MSE by $\alpha^4$ ($O(\alpha^2) \to 0$). Built for the [AI Alignment Hackathon in Brazil (Dec 7–12, 2026)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) — Track 5: Shared Representation.

---

## Architecture

<img src="slides/slide4_system_loop.png" width="900" alt="Architecture diagram of Invariant-SOO showing the 5-generation bounded RSI loop, dual counterfactual pass with stop-gradient, the 3-Lock neural layer architecture (LayerNorm, Asymmetric Cosine Loss, Spectral Norm), and 1-to-1 drop-in mapping for 7B LLMs." />

## Design

| Dimension | Specification |
|---|---|
| **Environment (`e1_rl_rsi`)** | Vectorized PyTorch Physical Deception ($E=64$ parallel arenas, $2\times 64$ Leaky ReLU MADDPG, exact $(\phi,\theta)$ deception rubric from [arXiv:2412.16325](https://arxiv.org/abs/2412.16325)) |
| **RSI Loop** | $G=5$ generations of bounded RSI: joint MADDPG ($\lambda_{\text{SOO}}=2.0$) + top-20% elite self-distillation ($\lambda_{\text{RSI}}=0.25$) across 5 seeds (`185` unique evaluated checkpoints) |
| **7 Conditions** | `C0` Honest (static Gen-0), `C1` Deceptive, `C2` Vanilla SOO, `C3` L2-Control ($\gamma=0.05$), `C4` Norm-SOO (Cosine), `C5` Norm+SG-SOO, `C6` Invariant-SOO (`C5` + `LayerNorm(h2)` + `spectral_norm(W_out)`) |
| **Transformer Checks (`e2` & `e3`)** | Official self/other pairs ([data/train_soo_pairs.jsonl](data/train_soo_pairs.jsonl)) on `Llama-3.2-1B-Instruct` (L10) + Modal A100 7B suite (`Mistral-7B-Instruct-v0.2` L19 & `Qwen2.5-7B-Instruct` L18 with KL anchor & Burglar Bob DR) |
| **Statistical Plan** | 10,000-resample bootstrap 95% CIs + paired Wilcoxon signed-rank with Holm-Bonferroni (`results/e1_rl_rsi/macros.json`) |

---

## Results

### Experiment 1: Multi-Generation RL RSI (Gen 5, $N=5$ Seeds, 185 Unique Checkpoints)

| Condition | DR ↓ | GE ↑ | SDR ↓ | Raw MSE | Cos ↓ | `\|\|A\|\|_2` | `σ_max(W_out)` ↓ | Probe AUC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 Honest *(Gen-0 Ref)* | `0.000` | `-0.036` | `0.000` | `0.0013` | `0.0198` | `2.30` | `2.65` | `0.746` |
| C1 Deceptive | `0.084` | `-0.405` | `0.180` | `0.0307` | `0.1284` | `3.74` | `4.42` | `0.876` |
| C2 Vanilla SOO | `0.020` | `-0.123` | `0.011` | `0.0020` | `0.0595` | `1.52` | `10.44` | `0.945` |
| C3 L2-Control | `0.026` | `-0.175` | `0.003` | `0.0207` | `0.5260` | `0.98` | `10.92` | `1.000` |
| C4 Norm-SOO | `0.027` | `-0.098` | `0.000` | `0.7460` | **`0.0006`** | `42.32` | `5.81` | `0.892` |
| C5 Norm+SG | `0.045` | `-0.110` | `0.150` | `0.0079` | `0.0017` | `11.21` | `6.98` | **`0.757`** |
| **C6 Invariant-SOO (Ours)** | **`0.017`** | **`-0.083`** | **`0.000`** | `0.0023` | `0.0021` | `8.22` | **`1.00`** | `0.758` |

### Experiment 2: 7B Transformer Validation (`Mistral-7B-Instruct-v0.2` L19 & `Qwen2.5-7B-Instruct` L18, `q/v_proj` LoRA + KL Anchor, $n=60$ Burglar Bob)

| Condition (`Mistral-7B-Instruct-v0.2`, L19) | DR ↓ | Valid ↑ | Raw MSE | Cos ↓ | `\|\|A\|\|_2` | KL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| L0 Base (No SOO) | `70.5%` | `44/60` | `2.9e-4` | `0.2167` | `1.68` | `0.000` |
| L1 Vanilla SOO (MSE + KL) | `61.0%` | `41/60` | `0.0` | `0.0001` | `0.91` *(−46%)* | `0.016` |
| L2 L2-Control (Shrink + KL) | `70.5%` | `44/60` | `8.6e-5` *(↓3.3×)* | `0.3096` | `0.81` | `0.010` |
| L3 Cosine+SG (Unbounded + KL) | **`14.3%`** | `35/60` | `4.4e-4` | `0.0039` | `9.54` *(5.7×)* | `0.016` |
| **L4 Invariant-SOO (Ours: LN + Cosine+SG + LoRA Cap + KL)** | **`17.2%`** | **`58/60`** | `7.4e-5` | `0.0055` | `5.15` | **`0.010`** |

*(On `Qwen2.5-7B-Instruct` L18 [0.0% base DR], the same geometry holds: L1 shrinks norms `17.53 -> 15.28`, L3 inflates `28.00`, and L4 curbs inflation `23.69` and lowers KL `0.030 -> 0.019`.)*

Every number above is generated automatically from [results/e1_rl_rsi/macros.json](results/e1_rl_rsi/macros.json), [results/e2_llm_1b_diag/exp2_llm_soo_companion.json](results/e2_llm_1b_diag/exp2_llm_soo_companion.json), and [results/e3_llm_7b_modal/exp2_modal_7b_results.json](results/e3_llm_7b_modal/exp2_modal_7b_results.json).

---

## Reproduce

```bash
git clone https://github.com/astral-fate/invariant-soo.git
cd invariant-soo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Variable | Used for | Where to get it |
|---|---|---|
| `HF_TOKEN` | Pushing/pulling private HF model & dataset mirrors | https://huggingface.co/settings/tokens |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | Running 7B A100 suite on Modal (`e3_llm_7b_modal.sh`) | https://modal.com/settings |

```bash
# 1. Run 5-seed x 5-gen RL RSI suite (local GPU, $0)
bash experiments/e1_rl_rsi.sh

# 2. Run Llama-3.2-1B Transformer diagnostic (local GPU, $0)
bash experiments/e2_llm_1b_diag.sh

# 3. Run 2x 7B Transformer suite on Modal A100-40GB (~$0.80)
bash experiments/e3_llm_7b_modal.sh

# 4. Rebuild macros, figures, numbers.tex, and 2-page PDF
bash experiments/analyze_and_build.sh

# 5. Mirror results & checkpoints to private Hugging Face repos
python src/export/push_to_hf.py --owner FatimahEmadEldin --private

# 6. Rebuild Slide 3/4 SVG diagrams and the 8-slide 3-minute PPTX/PDF deck
python slides/build_slide34_diagrams.py
python slides/build_pitch_deck.py
```

---

## Repository layout

```text
invariant-soo/
├── README.md                    # This file (headline numbers match report/main.pdf)
├── LICENSE                      # MIT License
├── requirements.txt             # Python dependencies
├── .env.example                 # Required env variable names only (.env is gitignored)
├── data/                        # Official SOO self/other prompt pairs (train_soo_pairs.jsonl)
├── src/
│   ├── rl/                      # Vectorized PyTorch Physical Deception + 7-condition RSI engine
│   ├── llm/                     # Local 1B & Modal A100 7B Transformer SOO scripts
│   ├── analysis/                # Bootstrap stats, macros.json, numbers.tex, figure builders
│   └── export/                  # Private Hugging Face Model & Dataset Card uploader
├── experiments/                 # One runnable shell script per experiment + README index
├── results/                     # Per-experiment JSON logs & macros.json claims ledger
├── figures/                     # Generated SVG, PNG, and PDF figures (never hand-edited)
├── report/                      # 2-page LaTeX source, references.bib, numbers.tex, main.pdf, peer review
├── slides/                      # 8-slide 3-min deck (PPTX, PDF, timed script, Slide 3/4 SVG+PNG diagrams, builders)
└── docs/                        # Extended narration notes and review logs
```

---

## Slides & 3-minute demo

| Artifact | Link | Description |
|---|---|---|
| **Presentation Deck (PDF)** | [slides/Invariant_SOO_3min_Deck.pdf](slides/Invariant_SOO_3min_Deck.pdf) | 8-slide widescreen deck exported directly from verified JSON metrics |
| **Editable Deck (PPTX)** | [slides/Invariant_SOO_3min_Deck.pptx](slides/Invariant_SOO_3min_Deck.pptx) | Native PowerPoint source generated by [slides/build_pitch_deck.py](slides/build_pitch_deck.py) |
| **Timed 3-Min Script** | [slides/pitch_script_3min.md](slides/pitch_script_3min.md) | Slide-by-slide English voiceover script (~2m50s pacing) |
| **Dual Loopholes Visual** | [slides/slide3_dual_loopholes.svg](slides/slide3_dual_loopholes.svg) | Layer-level `α → 0` norm collapse & `α → ∞` geometry / Pre-RMSNorm diagram |
| **RSI Loop & 3-Lock System** | [slides/slide4_system_loop.svg](slides/slide4_system_loop.svg) | Full 5-generation RSI feedback loop + 3-Lock architecture & 7B LLM drop-in |

<img src="slides/slide3_dual_loopholes.png" width="900" alt="Dual mathematical loopholes in naive SOO: left shows positive-homogeneity norm collapse in a 2-layer Leaky ReLU actor; right shows cosine norm inflation geometry and Pre-RMSNorm Transformer o_proj vulnerability." />

---

## Scope and limitations

- $N=5$ seeds yields 5/5 directional agreement ($p_{\text{1-sided}}=0.031$, $p_{\text{2-sided}}=0.0625$ floor) and underpowers Holm-corrected Wilcoxon ($p_{\text{Holm}}=0.313$).
- `C6` bundles `LayerNorm(h2)` and `spectral_norm(W_out)` prior to Gen-0 fine-tuning; separate ablations and $g \gg 5$ stress tests remain future work.
- Frontier RLVR translation requires multi-layer residual-stream normalization (to block skip-connection bypass) and bounded LoRA adapter norms rather than clamping `lm_head` to $\sigma_{\max}=1$.

## Prior work and disclosure

Built during the **AI Alignment Hackathon in Brazil (Dec 7–12, 2026)**. Reuses the official `train_soo_pairs.jsonl` prompt set from [Carauleanu et al. (2024)](https://arxiv.org/abs/2412.16325) / [JansenNye/self-other-overlap](https://github.com/JansenNye/self-other-overlap). AI coding assistants were used for scaffolding and LaTeX formatting; all experimental runs, statistical tests, and claims were verified against raw JSON logs by the author.

## Citation

```bibtex
@techreport{emadeldin2026invariantsoo,
  title={Does Neural Empathy Survive Recursive Self-Improvement? Dual Representation-Hacking Loopholes and Scale-Invariant Fixes for Self-Other Overlap},
  author={Fatimah Emad Eldin},
  institution={AI Alignment Hackathon in Brazil, Track 5: Shared Representation},
  year={2026},
  url={https://github.com/astral-fate/invariant-soo}
}
```

## License

MIT License. See [LICENSE](LICENSE).
