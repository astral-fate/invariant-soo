#!/usr/bin/env bash
# Rebuild every statistic, macro, figure and the paper PDF from results/ (no training).
set -euo pipefail
cd "$(dirname "$0")/.."
python src/analysis/exp4_stats.py results/e1_rl_rsi
python src/analysis/exp4_stats.py results/e4_rl_20seeds
python src/analysis/exp4_stats.py results/e7_rl_c9
if ls results/e9_rl_full/exp1_seed*.json >/dev/null 2>&1; then python src/analysis/exp9_stats.py results/e9_rl_full; fi
python src/analysis/build_paper20.py          # report/numbers20.tex + figures/fig2_rsi_20seeds.{pdf,png}
python src/analysis/build_architecture.py     # figures/fig0_architecture_invariant_soo.*
python slides/build_slide4_harness.py         # slides/slide4_harness.{svg,png}
(cd report && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex | grep "Output written")
