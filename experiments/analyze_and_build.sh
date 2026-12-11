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
python src/analysis/build_paper_final.py      # report/numbersfinal.tex (paper macros: e6, e9, e10, e11)
python src/analysis/build_fig_rsi_e9.py       # figures/fig2_rsi_e9.{pdf,png}
python -c "import sys; sys.path.insert(0, 'slides'); import build_slide34_diagrams as b; b.build_slide2(); b.build_slide3()"
python slides/build_slide4_harness.py         # slides/slide4_harness.{svg,png}
(cd report && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex | grep "Output written")
