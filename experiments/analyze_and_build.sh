#!/usr/bin/env bash
set -euo pipefail
python src/analysis/analyze_and_plot.py
python src/analysis/make_numbers_tex.py
python src/analysis/build_architecture.py
(cd report && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
