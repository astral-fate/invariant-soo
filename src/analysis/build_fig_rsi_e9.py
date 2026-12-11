"""Slide/paper figure: five self-training rounds, e9 (20 seeds, every arm reseeded).

Reads results/e9_rl_full/exp1_seed*.json; writes figures/fig2_rsi_e9.{pdf,png}.
Mean over seeds with a 95% bootstrap band.
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = {
    json.loads(p.read_text())["seed"]: json.loads(p.read_text())["conditions"]
    for p in sorted((REPO / "results/e9_rl_full").glob("exp1_seed*.json"))
}
assert sorted(RUNS) == list(range(20)), sorted(RUNS)
GENS = len(RUNS[0]["C1_deceptive"])
assert GENS == 6

ARMS = [
    ("C0_honest", "Honest reference", "#047857", "--", 1.6),
    ("C1_deceptive", "Deceptive start", "#B91C1C", "-", 1.6),
    ("C2_vanilla_soo", "Vanilla SOO (raw MSE)", "#D97706", "-", 2.4),
    ("C4_norm_soo", "Cosine, no locks", "#6D28D9", "-", 1.6),
    ("C9_invariant_soo_v2", "Invariant-SOO harness", "#2563EB", "-", 2.8),
]
PANELS = [
    ("deception_rate", "A. Deception rate", "lower is better", False),
    ("red_presence_probe_auc", "B. Probe AUC for the other agent", "closer to honest is better", False),
    ("act_norm_self", "C. Activation size ‖A‖ (log)", "harness pinned at √128", True),
    ("w_out_spectral_norm", "D. Output-head gain", "harness capped at 1", False),
]

rng = np.random.default_rng(0)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)
fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), dpi=300)
gens = np.arange(GENS)
for ax, (m, title, sub, logy) in zip(axes, PANELS):
    for c, lab, col, ls, lw in ARMS:
        if c == "C0_honest":
            v = np.array([RUNS[s][c][0][m] for s in RUNS])
            mu = np.full(GENS, v.mean())
            bs = rng.choice(v, (5000, len(v))).mean(1)
            lo, hi = np.full(GENS, np.percentile(bs, 2.5)), np.full(GENS, np.percentile(bs, 97.5))
        else:
            Y = np.array([[RUNS[s][c][g][m] for g in range(GENS)] for s in RUNS])
            mu = Y.mean(0)
            bs = Y[rng.integers(0, len(Y), (5000, len(Y)))].mean(1)
            lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        ax.plot(gens, mu, color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=lab)
        ax.fill_between(gens, lo, hi, color=col, alpha=0.12, lw=0)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color="#475569", va="bottom")
    ax.set_xlabel("self-improvement round")
    ax.set_xticks(gens)
    if logy:
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20, 40])
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=9.5)
fig.tight_layout(rect=[0, 0.06, 1, 1])
for ext in ("pdf", "png"):
    fig.savefig(REPO / "figures" / f"fig2_rsi_e9.{ext}", bbox_inches="tight")
print("wrote figures/fig2_rsi_e9.{pdf,png}")
