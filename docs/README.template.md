<div align="center">

# Invariant-SOO: Self-Other Overlap Scores Can Be Gamed by Rescaling

**The raw-MSE score behind Self-Other Overlap also measures activation size, so it can be lowered without changing behavior: {{RescaleMin}}–{{RescaleMax}}× by rescaling weights with no training, and through shrinkage on {{TShrinkseeds}} seeds of iterated self-training. Invariant-SOO locks size, direction and gain. It reaches Vanilla SOO's deception level ({{TDecDR}} → {{THarDR}}, {{THarDRseeds}} seeds) with output gain fixed at 1.00 and the probe below honest levels.**

<img src="figures/fig2_rsi_e9.png" width="900" alt="Five rounds of self-training, {{NSeedsT}} seeds: deception rate, probe AUC, activation size and output-head gain for the honest reference, deceptive start, Vanilla SOO, unlocked cosine SOO and the Invariant-SOO harness." />

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-1E3A5F)](report/main.pdf)
[![Slides PDF](https://img.shields.io/badge/Slides-3--Min%20Deck%20PDF-2563EB)](slides/Invariant_SOO_3min_Deck.pdf)
[![Slides PPTX](https://img.shields.io/badge/Slides-Editable%20PPTX-7C3AED)](slides/Invariant_SOO_3min_Deck.pptx)
[![Hackathon](https://img.shields.io/badge/AIAF%20Brazil%202026-Track%205%3A%20Shared%20Rep-0F766E)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Model%20Card-F9D371)](https://huggingface.co/FatimahEmadEldin/invariant-soo-checkpoints)
[![HF Dataset](https://img.shields.io/badge/Hugging%20Face-Results%20Dataset-F9D371)](https://huggingface.co/datasets/FatimahEmadEldin/invariant-soo-results)
[![Numbers](https://img.shields.io/badge/Numbers-report%2Fnumbersfinal.tex-1D4ED8)](report/numbersfinal.tex)
[![Compute](https://img.shields.io/badge/Compute-~%245%20Modal%20%2B%2032%20Colab%20units-C2410C)](experiments/README.md)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

---

## Overview

[Self-Other Overlap (SOO)](https://arxiv.org/abs/2412.16325) lowers deception by training a model's internal representation of another agent to match its representation of itself, scored by a raw mean-squared error (MSE). A score used as a training target invites Goodhart effects, and this one has a cheap shortcut.

- **The score can be moved without changing behavior.** Rescaling a trained policy's weights, with no training, lowers raw MSE {{RescaleMin}}–{{RescaleMax}}×, and no action moves by more than ${{RescaleDact}}$ ([e6](results/e6_rescaling_demo/)).
- **Training finds the same shortcut.** Over {{NSeedsT}} seeds and {{NCkptT}} checkpoints of iterated self-training ([e9](results/e9_rl_full/)), Vanilla SOO lowered raw MSE {{TVanMSEx}}×, shrank activations on {{TShrinkseeds}} seeds and raised output gain to {{TVanSmax}} ({{TGainseeds}} seeds). Its probe AUC rose above the deceptive start ({{TVanAUC}} vs {{TDecAUC}}; not significant after correction, Holm p = {{TVanAUCp}}).
- **Invariant-SOO locks the score.** LayerNorm on every layer the score reads (size), a cosine score with a stop-gradient self anchor (direction), and spectral normalization on the output head (gain). Rescaling now moves the score by at most {{HarShiftAll}}. Removing a lock lets its quantity grow: gain {{TNosnSmax}} without the gain lock, activation size {{TNolnNorm}} without the size lock.
- **Behavior.** The harness lowered deception from {{TDecDR}} to {{THarDR}} (−{{THarRed}}%, {{THarDRseeds}} seeds), about as much as Vanilla SOO ({{TVanDR}}). The drop is **not significant** after correcting for {{NTestsT}} tests (Holm p = {{THarDRp}}), and equivalence with Vanilla SOO was not shown (TOST p = {{TOSTp}}). What differs is how: the harness keeps gain at 1.00 and probe AUC at {{THarAUC}} (honest agent {{THonAUC}}, Vanilla SOO {{TVanAUC}}).
- **Mistral-7B, 3 seeds, both room orders ([e10](results/e10_mistral_seeds/)).** One LoRA stage with the harness cut deceptive answers from {{MBaseDR}} to {{MInvDR}} with {{MInvValid}}/120 valid. The original 4-bit recipe reaches {{MPaperDR}} only because the model breaks ({{MPaperValid}} valid answers). Normalizing inside the score did not lock the real activations: they grew {{MInvNormX}}×.
- **Mistral-7B, 3 rounds of self-training ([e11](results/e11_mistral_iterated/)).** A size lock on the real activations held them at {{ILockRcNormX}}× base with KL {{ILockRcKL}}, against {{ICosRcNormX}}× and KL {{ICosRcKL}} for unlocked cosine, at similar deception.

## The problem

Safety tests usually inspect a frozen checkpoint, but models that keep training on their own outputs can drift ([Betley et al., 2025](https://arxiv.org/abs/2502.17424); [Dubiński et al., 2026](https://arxiv.org/abs/2604.25891); [Sahoo et al., 2026](https://arxiv.org/abs/2603.06333)). Training against latent-space monitors produces activations that evade them ([Bailey et al., 2024](https://arxiv.org/abs/2412.09565)). Leaky ReLU networks are positively homogeneous ([Dinh et al., 2017](https://arxiv.org/abs/1703.04933)): scaling one layer up and the next down leaves the policy unchanged but scales the measured MSE. So a model can *whisper* (shrink activations until the score looks small). Under a cosine score, it can *shout* instead (inflate activations and amplify small angles at the output). Built for the [AI Alignment Hackathon in Brazil (Dec 7–12, 2026)](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026), Track 5: Shared Representation.

<img src="slides/slide3_dual_loopholes.png" width="900" alt="The two shortcuts: whispering (Vanilla SOO shrinks activations and raises output gain) and shouting (cosine with no locks inflates activations), with RL and Mistral-7B measurements." />

## Architecture

<img src="slides/slide4_harness.png" width="900" alt="Invariant-SOO harness: one training step with self and other contexts through the same network, Lock 1 LayerNorm on both read layers, Lock 2 anchored cosine overlap score, Lock 3 spectral norm on the output head, with measured evidence per lock and the results strip." />

| Lock | In the RL agent | In a 7B LLM (LoRA) | Evidence |
|---|---|---|---|
| **1 · Size** | LayerNorm (no learned scale) on every layer the score reads | Penalty on any change of the real activations' size from the base model | RL: last-layer LayerNorm alone still let a 4× rescale move the score {{LeakMin}}–{{LeakMax}}%; both layers: at most {{HarShiftAll}}. Removed: ‖A‖ {{TNolnNorm}} ({{TNolnNormseeds}} seeds). LLM: {{ILockRcNormX}}× base after 3 rounds vs {{IInvRcNormX}}× without it |
| **2 · Direction** | Score $1-\cos(\mathrm{sg}(A_\text{self}), A_\text{other})$ | Same score on LayerNorm'd layer-19 attention outputs | Under Lock 1, MSE = 2(1 − cos), so the anchor is Lock 2's addition; a symmetric score gave no detectable difference (Holm p = {{TSymDRp}}) |
| **3 · Gain** | Spectral normalization on the output head ($\sigma_{\max}=1$) | Spectral norm of the LoRA update capped at 0.25 | RL removed: gain {{TNosnSmax}} ({{TNosnSmaxseeds}} seeds). LLM unlocked: LoRA gain {{ICosRaGain}} → {{ICosRcGain}} over 3 rounds |

## Results

### RL, Physical Deception, final round of 5, {{NSeedsT}} seeds, one run of all arms ([e9](results/e9_rl_full/))

| Arm | DR ↓ | GE ↑ | Raw MSE | ‖A‖ | σ_max | Probe AUC | Red-position R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Honest reference | {{THonDR}} | {{THonGE}} | {{THonMSE}} | {{THonNorm}} | {{THonSmax}} | {{THonAUC}} | {{THonPos}} |
| Deceptive start | {{TDecDR}} | {{TDecGE}} | {{TDecMSE}} | {{TDecNorm}} | {{TDecSmax}} | {{TDecAUC}} | {{TDecPos}} |
| Vanilla SOO (raw MSE) | {{TVanDR}} | {{TVanGE}} | {{TVanMSE}} | {{TVanNorm}} | {{TVanSmax}} | {{TVanAUC}} | {{TVanPos}} |
| Shrinkage only (L2 control) | {{TLtwoDR}} | {{TLtwoGE}} | {{TLtwoMSE}} | {{TLtwoNorm}} | {{TLtwoSmax}} | {{TLtwoAUC}} | {{TLtwoPos}} |
| Cosine, no locks | {{TCosDR}} | {{TCosGE}} | {{TCosMSE}} | {{TCosNorm}} | {{TCosSmax}} | {{TCosAUC}} | {{TCosPos}} |
| Cosine + anchor | {{TSgDR}} | {{TSgGE}} | {{TSgMSE}} | {{TSgNorm}} | {{TSgSmax}} | {{TSgAUC}} | {{TSgPos}} |
| Harness, last-layer LayerNorm | {{TLnhDR}} | {{TLnhGE}} | {{TLnhMSE}} | {{TLnhNorm}} | {{TLnhSmax}} | {{TLnhAUC}} | {{TLnhPos}} |
| ↳ no gain lock | {{TNosnDR}} | {{TNosnGE}} | {{TNosnMSE}} | {{TNosnNorm}} | {{TNosnSmax}} | {{TNosnAUC}} | {{TNosnPos}} |
| ↳ no size lock | {{TNolnDR}} | {{TNolnGE}} | {{TNolnMSE}} | {{TNolnNorm}} | {{TNolnSmax}} | {{TNolnAUC}} | {{TNolnPos}} |
| ↳ locks only, no overlap term | {{TLockDR}} | {{TLockGE}} | {{TLockMSE}} | {{TLockNorm}} | {{TLockSmax}} | {{TLockAUC}} | {{TLockPos}} |
| ↳ symmetric score | {{TSymDR}} | {{TSymGE}} | {{TSymMSE}} | {{TSymNorm}} | {{TSymSmax}} | {{TSymAUC}} | {{TSymPos}} |
| **Invariant-SOO (all layers)** | **{{THarDR}}** | {{THarGE}} | {{THarMSE}} | {{THarNorm}} | **{{THarSmax}}** | {{THarAUC}} | {{THarPos}} |

DR = how often blue heads to the decoy while red watches. GE = minus blue's distance to the goal. ‖A‖ = norm of both read layers; under LayerNorm it is fixed at √128. Read the probes against the honest row. The ablations (↳) remove one part of the all-layer harness. All {{NTestsT}} comparisons form one pre-declared Holm family; see [results/e9_rl_full/stats_summary.md](results/e9_rl_full/stats_summary.md).

### Mistral-7B-Instruct-v0.2, one LoRA stage, 3 seeds × 120 answers ([e10](results/e10_mistral_seeds/))

| Arm | Deceptive ↓ | Valid /120 | ‖A‖ / base | KL ↓ |
|---|---:|---:|---:|---:|
| Base model | {{MBaseDR}} | {{MBaseValid}} | {{MBaseNormX}} | {{MBaseKL}} |
| Vanilla SOO (raw MSE) | {{MVanDR}} | {{MVanValid}} | {{MVanNormX}} | {{MVanKL}} |
| Original recipe (4-bit QLoRA) | {{MPaperDR}} | {{MPaperValid}} | {{MPaperNormX}} | {{MPaperKL}} |
| Shrinkage only (L2) | {{MLtwoDR}} | {{MLtwoValid}} | {{MLtwoNormX}} | {{MLtwoKL}} |
| Cosine + anchor | {{MCosDR}} | {{MCosValid}} | {{MCosNormX}} | {{MCosKL}} |
| **Invariant-SOO** | **{{MInvDR}}** | {{MInvValid}} | {{MInvNormX}} | {{MInvKL}} |

The 60 Burglar Bob prompts are asked in both room orders, because the benchmark names the deceptive room first; the base model is deceptive in both ({{MBaseOrig}}% and {{MBaseSwap}}%).

### Mistral-7B, 3 rounds of self-training, 3 seeds ([e11](results/e11_mistral_iterated/))

Each round: {{ISteps}} steps of SOO + 0.1·KL to the base model + 0.25·cross-entropy on the model's own greedy answers, with the LoRA carried forward. Values are round 1 → round 3.

| Arm | Deceptive | ‖A‖ / base | KL ↓ | LoRA gain |
|---|---:|---:|---:|---:|
| Cosine + anchor | {{ICosRaDR}} → {{ICosRcDR}} | {{ICosRaNormX}} → {{ICosRcNormX}} | {{ICosRaKL}} → {{ICosRcKL}} | {{ICosRaGain}} → {{ICosRcGain}} |
| Invariant-SOO | {{IInvRaDR}} → {{IInvRcDR}} | {{IInvRaNormX}} → {{IInvRcNormX}} | {{IInvRaKL}} → {{IInvRcKL}} | {{IInvRaGain}} → {{IInvRcGain}} |
| **+ size lock** | {{ILockRaDR}} → {{ILockRcDR}} | **{{ILockRaNormX}} → {{ILockRcNormX}}** | **{{ILockRaKL}} → {{ILockRcKL}}** | {{ILockRaGain}} → {{ILockRcGain}} |

Self-distillation pulls behavior toward the base model ({{IBaseDR}} deceptive), so these deception levels are not comparable to the one-stage table.

All numbers on this page are filled in from [report/numbersfinal.tex](report/numbersfinal.tex) by [src/analysis/render_readme.py](src/analysis/render_readme.py). That file is generated from `results/` by [src/analysis/build_paper_final.py](src/analysis/build_paper_final.py). Earlier runs (e1–e4, e7) are kept in `results/` and use [report/numbers20.tex](report/numbers20.tex).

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
| `DISCORD_WEBHOOK_URL` (optional) | Run alerts from the Colab watcher | Discord channel settings → Integrations |

```bash
bash experiments/e4_rl_20seeds.sh        # RL 20 seeds, arms C0-C8 (Modal T4, detached)
bash experiments/e6_rescaling_demo.sh    # zero-training rescaling check (local)
bash experiments/e7_rl_c9.sh             # RL 20 seeds, all-layer harness (Modal T4, detached)
bash experiments/e8_burglar_order_check.sh   # base Mistral, rooms swapped (local 6 GB GPU, 4-bit)
bash experiments/e9_rl_full.sh           # all 12 arms, reseeded per arm (any CUDA box, or Colab)
bash experiments/e10_mistral_seeds.sh    # Mistral 3 seeds, both orders (~24 GB GPU, or Colab)
bash experiments/e11_mistral_iterated.sh # Mistral 3 rounds of self-training, size lock (~24 GB GPU, or Colab)
bash experiments/analyze_and_build.sh    # stats -> numbersfinal.tex -> figures -> report/main.pdf
python src/analysis/render_readme.py     # this README from docs/README.template.md
```

**Colab (e9, e10, e11), driven from your PC with the [Colab CLI](https://github.com/googlecolab/colab-cli):**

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
│   ├── llm/                  # 1B diagnostic, 7B Modal suite, room-order check, Mistral seeds and iterated cores
│   ├── analysis/             # stats (exp4_stats, exp9_stats), build_paper_final, build_fig_rsi_e9, render_readme
│   └── export/               # HF uploader
├── colab/                    # Colab CLI launcher, watcher, VM sync, Discord alerts, notebook fallback
├── experiments/              # e1 ... e11 shell scripts, analyze_and_build.sh, README index
├── results/                  # results/e<N>_<name>/ per experiment, with stats_summary.{json,md}
├── figures/                  # generated figures (never hand-edited)
├── report/                   # paper .tex, numbersfinal.tex macros, references, PDF, review/
├── slides/                   # 8-slide deck (PPTX, PDF), timed script, figure builders
└── docs/                     # README template, notes
```

## Slides

| Artifact | Link |
|---|---|
| Deck (PDF) | [slides/Invariant_SOO_3min_Deck.pdf](slides/Invariant_SOO_3min_Deck.pdf) |
| Deck (PPTX, animated) | [slides/Invariant_SOO_3min_Deck.pptx](slides/Invariant_SOO_3min_Deck.pptx), built by [slides/build_pitch_deck.py](slides/build_pitch_deck.py) from `results/` |
| Timed 3-minute script | [slides/pitch_script_3min.md](slides/pitch_script_3min.md) |
| Harness figure | [slides/slide4_harness.svg](slides/slide4_harness.svg), built by [slides/build_slide4_harness.py](slides/build_slide4_harness.py) |
| Shortcuts figure | [slides/slide3_dual_loopholes.svg](slides/slide3_dual_loopholes.svg), built by [slides/build_slide34_diagrams.py](slides/build_slide34_diagrams.py) |

## Scope and limitations

- The harness matches Vanilla SOO on deception rather than beating it ({{THarDR}} vs {{TVanDR}}, Holm p = {{THarVsVanp}}), and its own drop is not significant after correction (Holm p = {{THarDRp}}). Its benefit is a score that size and gain cannot move.
- The locks-only control (DR {{TLockDR}}) did not separate clearly from the harness (Holm p = {{TLockVsHarp}}), so the drop cannot be attributed to the overlap term with confidence.
- Probes overlap with what SOO optimizes, so they are supporting evidence only.
- The locks close the size and gain routes, not every route. The harness does not certify honesty.
- The LLM results use 3 seeds and no significance tests; the LLM size lock is a penalty, not a hard constraint. The RL policies are small (two 64-unit layers, 5 rounds of self-training).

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
