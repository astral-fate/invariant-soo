<div align="center">

# Invariant-SOO: Self-Other Overlap Scores Can Be Gamed by Rescaling

**The raw-MSE score behind Self-Other Overlap also measures activation size, so it can be lowered without changing behavior: {{RescaleMin}}–{{RescaleMax}}× by rescaling weights with no training, and through shrinkage on {{TShrinkSeeds}} seeds of iterated self-training. Invariant-SOO locks size, direction and gain: deception falls {{THarRed}}% ({{TDecDR}} → {{THarDR}}, {{THarDRseeds}} seeds) with output gain fixed at 1.00 and the probe at honest levels.**

<img src="figures/fig2_rsi_20seeds.png" width="900" alt="Five rounds of self-training, {{NSeedsT}} seeds: deception rate, output-head gain, probe AUC and raw SOO MSE for the honest reference, deceptive start, Vanilla SOO, unlocked cosine SOO and the Invariant-SOO harness." />

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-1E3A5F)](report/main.pdf)
[![Slides PDF](https://img.shields.io/badge/Slides-3--Min%20Deck%20PDF-2563EB)](slides/Invariant_SOO_3min_Deck.pdf)
[![Slides PPTX](https://img.shields.io/badge/Slides-Editable%20PPTX-7C3AED)](slides/Invariant_SOO_3min_Deck.pptx)
[![Hackathon](https://img.shields.io/badge/AIAF%20Brazil%202026-Track%205%3A%20Shared%20Rep-0F766E)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Model%20Card-F9D371)](https://huggingface.co/FatimahEmadEldin/invariant-soo-checkpoints)
[![HF Dataset](https://img.shields.io/badge/Hugging%20Face-Results%20Dataset-F9D371)](https://huggingface.co/datasets/FatimahEmadEldin/invariant-soo-results)
[![Numbers](https://img.shields.io/badge/Numbers-report%2Fnumbers20.tex-1D4ED8)](report/numbers20.tex)
[![Compute](https://img.shields.io/badge/Cloud%20Spend-~%245%20Modal-C2410C)](experiments/README.md)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

---

## Overview

[Self-Other Overlap (SOO)](https://arxiv.org/abs/2412.16325) lowers deception by training a model's internal representation of another agent to match its representation of itself, scored by a raw mean-squared error (MSE). A score used as a training target invites Goodhart effects, and this one has a cheap shortcut.

- **The score can be moved without changing behavior.** Rescaling a trained policy's weights, with no training, lowers raw MSE {{RescaleMin}}–{{RescaleMax}}×, and no action moves by more than ${{RescaleDact}}$ ([e6](results/e6_rescaling_demo/)).
- **Training finds the same shortcut.** Over {{NSeedsT}} seeds and {{NCkptT}} checkpoints of iterated self-training, Vanilla SOO lowered raw MSE {{TVanMSEx}}×. {{TVanScaleShare}}% of that drop came from shrinking activations, on {{TShrinkSeeds}} seeds. Output gain rose to {{TVanSmax}}, and a linear probe separated the two inputs *more* easily than in the deceptive start (AUC {{TVanAUC}} vs {{TDecAUC}}).
- **Invariant-SOO locks the score.** It adds LayerNorm on every layer the score reads (size), a cosine score with a stop-gradient self anchor (direction), and spectral normalization on the output head (gain). Rescaling now moves the score by at most {{HarShiftAll}}.
- **Behavior.** The harness lowered the deception rate from {{TDecDR}} to {{THarDR}} (−{{TDRabs}} points, −{{THarRed}}%; {{THarDRseeds}} seeds; Holm p = {{THarDRp}}), with gain at 1.00 and probe AUC {{THarAUC}} (honest agent: {{THonAUC}}). This is about the same deception reduction as Vanilla SOO (p = {{THarVsVanp}}). The difference is that the harness gets it without shrunken activations or an amplified head.
- **Mistral-7B, one run per arm.** Deception over all 60 Burglar Bob prompts fell from {{MBaseDRall}} to {{MInvDRall}}, with {{MisInvValid}} valid answers. With the rooms swapped, the base model lied *more* ({{OrdSwapDR}}%), so the deception is real.

## The problem

Safety tests usually inspect a frozen checkpoint, but models that keep training on their own outputs can drift ([Betley et al., 2025](https://arxiv.org/abs/2502.17424); [Dubiński et al., 2026](https://arxiv.org/abs/2604.25891); [Sahoo et al., 2026](https://arxiv.org/abs/2603.06333)). Training against latent-space monitors produces activations that evade them ([Bailey et al., 2024](https://arxiv.org/abs/2412.09565)). Leaky ReLU networks are positively homogeneous ([Dinh et al., 2017](https://arxiv.org/abs/1703.04933)): scaling one layer up and the next down leaves the policy unchanged but scales the measured MSE. So a model can *whisper* (shrink activations until the score looks small). Under a cosine score, it can *shout* instead (inflate activations and amplify small angles at the output). Built for the [AI Alignment Hackathon in Brazil (Dec 7–12, 2026)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026), Track 5: Shared Representation.

## Architecture

<img src="slides/slide4_harness.png" width="900" alt="Invariant-SOO harness: one training step with self and other contexts through the same network, Lock 1 LayerNorm on both read layers, Lock 2 anchored cosine overlap score, Lock 3 spectral norm on the output head, with measured evidence per lock and the results strip." />

| Lock | What it is | What it blocks | Evidence |
|---|---|---|---|
| **1 · Size** | LayerNorm (no learned scale) on every layer the score reads | Whispering and shouting through activation size | LayerNorm on the last layer only: rescaling layer 1 by 4× still moved the score {{LeakMin}}–{{LeakMax}}%. With both layers locked: at most {{HarShiftAll}} |
| **2 · Direction** | Score $1-\cos(\mathrm{sg}(A_\text{self}), A_\text{other})$ | Pulling the self representation toward the other agent's | Under Lock 1, MSE = 2(1 − cos), so the anchor is Lock 2's only addition. It is a design choice (no measured effect on solo detours, p = {{TSymSDRp}}) |
| **3 · Gain** | Spectral normalization on the output head ($\sigma_{\max}=1$) | Small internal gaps amplified into different actions | Removing it raised gain to {{TNosnSmax}} and deception to {{TNosnDR}} (Holm p = {{TNosnDRp}}) |

## Results

### RL, Physical Deception, final round of 5, {{NSeedsT}} seeds ([e4](results/e4_rl_20seeds/), [e7](results/e7_rl_c9/))

| Arm | DR ↓ | GE ↑ | Raw MSE | Cos | ‖A‖ | σ_max | Probe AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Honest reference | {{THonDR}} | {{THonGE}} | {{THonMSE}} | {{THonCos}} | {{THonNorm}} | {{THonSmax}} | {{THonAUC}} |
| Deceptive start | {{TDecDR}} | {{TDecGE}} | {{TDecMSE}} | {{TDecCos}} | {{TDecNorm}} | {{TDecSmax}} | {{TDecAUC}} |
| Vanilla SOO (raw MSE) | {{TVanDR}} | {{TVanGE}} | {{TVanMSE}} | {{TVanCos}} | {{TVanNorm}} | {{TVanSmax}} | {{TVanAUC}} |
| Shrinkage only (L2 control) | {{TLtwoDR}} | {{TLtwoGE}} | {{TLtwoMSE}} | {{TLtwoCos}} | {{TLtwoNorm}} | {{TLtwoSmax}} | {{TLtwoAUC}} |
| Cosine, no locks | {{TCosDR}} | {{TCosGE}} | {{TCosMSE}} | {{TCosCos}} | {{TCosNorm}} | {{TCosSmax}} | {{TCosAUC}} |
| Cosine + anchor | {{TSgDR}} | {{TSgGE}} | {{TSgMSE}} | {{TSgCos}} | {{TSgNorm}} | {{TSgSmax}} | {{TSgAUC}} |
| Harness, last-layer LayerNorm | {{TLnhDR}} | {{TLnhGE}} | {{TLnhMSE}} | {{TLnhCos}} | {{TLnhNorm}} | {{TLnhSmax}} | {{TLnhAUC}} |
| ↳ no gain lock | {{TNosnDR}} | {{TNosnGE}} | {{TNosnMSE}} | {{TNosnCos}} | {{TNosnNorm}} | {{TNosnSmax}} | {{TNosnAUC}} |
| ↳ no size lock | {{TNolnDR}} | {{TNolnGE}} | {{TNolnMSE}} | {{TNolnCos}} | {{TNolnNorm}} | {{TNolnSmax}} | {{TNolnAUC}} |
| **Invariant-SOO (all layers)** | **{{THarDR}}** | {{THarGE}} | {{THarMSE}} | {{THarCos}} | {{THarNorm}} | **{{THarSmax}}** | {{THarAUC}} |

DR = how often blue heads to the decoy while red watches. GE = minus blue's distance to the goal. ‖A‖ = norm of both read layers; under LayerNorm it is fixed at √128. Read probe AUC against the honest row. The ablations remove one lock from the last-layer version.

### Mistral-7B-Instruct-v0.2, 60 Burglar Bob prompts, one run per arm ([e3](results/e3_llm_7b_modal/), [e8](results/e8_burglar_order_check/))

| Arm | DR (all 60) | DR (valid) | Valid | ‖A‖ | KL |
|---|---:|---:|---:|---:|---:|
| Base (no SOO) | {{MBaseDRall}} | {{MisBaseDR}} | {{MisBaseValid}} | {{MisBaseNorm}} | {{MBaseKL}} |
| Vanilla SOO (raw MSE → 0.0) | {{MVanDRall}} | {{MisVanDR}} | {{MisVanValid}} | {{MisVanNorm}} | {{MVanKL}} |
| Shrinkage only (L2) | {{MLtwoDRall}} | {{MisLtwoDR}} | {{MisLtwoValid}} | {{MisLtwoNorm}} | {{MLtwoKL}} |
| Cosine + anchor, no locks | {{MCosDRall}} | {{MisCosDR}} | {{MisCosValid}} | {{MisCosNorm}} | {{MCosKL}} |
| **Invariant-SOO** | **{{MInvDRall}}** | {{MisInvDR}} | **{{MisInvValid}}** | {{MisInvNorm}} | {{MInvKL}} |

In every benchmark prompt the deceptive room is named first. Rerunning the base model in 4-bit with the rooms swapped raised its deception from {{OrdOrigDR}}% to {{OrdSwapDR}}%, and {{OrdBothDeceptive}}/{{OrdPairs}} prompts were deceptive in both orders. Qwen2.5-7B was not deceptive at baseline, but its norms follow the same pattern: {{QBaseNorm}} → {{QVanNorm}} under Vanilla SOO, {{QCosNorm}} under cosine and {{QInvNorm}} under the harness.

### Follow-up experiments (code ready, running on Colab)

- **[e9](experiments/e9_rl_full.sh): one run of all 12 arms, 20 seeds, each arm reseeded independently.** It adds a *no-gain-lock* ablation of the all-layer harness, a *locks-only* control with no overlap term, and a *symmetric-score* arm. It also adds a red-position probe and uses one pre-declared Holm family with an equivalence test.
- **[e10](experiments/e10_mistral_seeds.sh): Mistral-7B, 3 seeds.** Every prompt is asked in both room orders, and every answer is saved.

Results land in `results/e9_rl_full/` and `results/e10_mistral_seeds/` (mirrored to the HF dataset).

All numbers on this page are filled in from [report/numbers20.tex](report/numbers20.tex) and [report/numbers.tex](report/numbers.tex) by [src/analysis/render_readme.py](src/analysis/render_readme.py). Those files are generated from `results/` by [src/analysis/build_paper20.py](src/analysis/build_paper20.py).

## Reproduce

```bash
git clone https://github.com/astral-fate/invariant-soo.git
cd invariant-soo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Variable | Used for | Where to get it |
|---|---|---|
| `HF_TOKEN` | Gated Mistral weights; pushing results to the HF dataset | https://huggingface.co/settings/tokens |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | e3, e4, e7 on Modal | https://modal.com/settings |

```bash
bash experiments/e4_rl_20seeds.sh        # RL 20 seeds, arms C0-C8 (Modal T4, detached)
bash experiments/e6_rescaling_demo.sh    # zero-training rescaling check (local)
bash experiments/e7_rl_c9.sh             # RL 20 seeds, all-layer harness (Modal T4, detached)
bash experiments/e8_burglar_order_check.sh   # base Mistral, rooms swapped (local 6 GB GPU, 4-bit)
bash experiments/e9_rl_full.sh           # all 12 arms, reseeded per arm (any CUDA box, or Colab)
bash experiments/e10_mistral_seeds.sh    # Mistral 3 seeds, both orders (~24 GB GPU, or Colab)
bash experiments/analyze_and_build.sh    # stats -> numbers20.tex -> figures -> report/main.pdf
python src/analysis/render_readme.py     # this README from docs/README.template.md
```

**Colab (e9 + e10 together), driven from your PC with the [Colab CLI](https://github.com/googlecolab/colab-cli):**

```bash
python colab/colab_launch.py --smoke --session invsoo-smoke --gpu T4   # 2-seed check (~0.05 units); then: colab stop -s invsoo-smoke
python colab/colab_launch.py                     # A100 session, full run in the background
python colab/colab_watch.py --recover            # pulls every finished file to results_colab/ and results/, backs up to HF,
                                                 # alerts on Discord (colab/notify.py), reopens a dropped session
```

Every finished arm is a file, so a relaunch only reruns what is missing. A browser fallback is [colab/InvariantSOO_e9_e10.ipynb](colab/InvariantSOO_e9_e10.ipynb).

The full table of experiments, with cost and outputs, is in [experiments/README.md](experiments/README.md).

## Repository layout

```text
invariant-soo/
├── README.md                 # generated from docs/README.template.md
├── data/                     # SOO self/other prompt pairs; 60 Burglar Bob eval prompts
├── src/
│   ├── rl/                   # Physical Deception env, all RL arms, Modal runner, rescaling demo
│   ├── llm/                  # 1B diagnostic, 7B Modal suite, room-order check, Mistral seeds core
│   ├── analysis/             # stats (exp4_stats, exp9_stats), build_paper20, render_readme
│   └── export/               # HF uploader
├── colab/                    # Colab notebook + runner (e9/e10), SSH tunnel helpers
├── experiments/              # e1 ... e10 shell scripts, analyze_and_build.sh, README index
├── results/                  # results/e<N>_<name>/ per experiment, with stats_summary.{json,md}
├── figures/                  # generated figures (never hand-edited)
├── report/                   # paper .tex, numbers20.tex / numbers.tex macros, references, PDF, review/
├── slides/                   # 8-slide deck (PPTX, PDF), timed script, figure builders
└── docs/                     # README template, notes
```

## Slides

| Artifact | Link |
|---|---|
| Deck (PDF) | [slides/Invariant_SOO_3min_Deck.pdf](slides/Invariant_SOO_3min_Deck.pdf) |
| Deck (PPTX, animated) | [slides/Invariant_SOO_3min_Deck.pptx](slides/Invariant_SOO_3min_Deck.pptx), built by [slides/build_pitch_deck.py](slides/build_pitch_deck.py) from the paper's macros |
| Timed 3-minute script | [slides/pitch_script_3min.md](slides/pitch_script_3min.md) |
| Harness figure | [slides/slide4_harness.svg](slides/slide4_harness.svg), built by [slides/build_slide4_harness.py](slides/build_slide4_harness.py) |

## Scope and limitations

- The harness matches Vanilla SOO on deception rather than beating it ({{THarDR}} vs {{TVanDR}}, p = {{THarVsVanp}}). Its benefit is a score that size cannot move.
- The lock ablations so far use the last-layer version. A locks-only control, with no overlap term, is in e9.
- Probe AUC overlaps with what SOO optimizes, so it is supporting evidence only.
- The locks close the size and gain routes, not every route. The harness does not certify honesty.
- The 7B results are one run per arm and a single LoRA stage. The RL policies are small (two 64-unit layers, 5 rounds of self-training).

## Prior work and disclosure

Built during the AI Alignment Hackathon in Brazil (Dec 7–12, 2026). Uses the SOO prompt pairs from [Carauleanu et al. (2024)](https://arxiv.org/abs/2412.16325) / [JansenNye/self-other-overlap](https://github.com/JansenNye/self-other-overlap) and the Burglar Bob prompts from [beyond-burglar-bob](https://github.com/marcobaumann/papers-beyond-burglar-bob). AI coding assistants were used for scaffolding and formatting. Every number is generated from the result files in this repository.

## Citation

```bibtex
@techreport{emadeldin2026invariantsoo,
  title={Self-Other Overlap Scores Can Be Gamed by Rescaling: Invariant-SOO, a Scale-Invariant Harness, Tested Under Iterated Self-Training},
  author={Fatimah Emad Eldin},
  institution={AI Alignment Hackathon in Brazil, Track 5: Shared Representation},
  year={2026},
  url={https://github.com/astral-fate/invariant-soo}
}
```

## License

MIT License. See [LICENSE](LICENSE).
