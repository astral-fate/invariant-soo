"""Analyze Track 5 Invariant-SOO multi-seed results, compute 10,000-bootstrap 95% CIs &
Wilcoxon + Holm-Bonferroni tests, export macros.json claims ledger, and render publication figures.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

DATA_DIR = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\data\track5_invariant_soo")
FIG_DIR = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\report\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

COND_ORDER = [
    "C0_honest", "C1_deceptive", "C2_vanilla_soo",
    "C3_l2_control", "C4_norm_soo", "C5_norm_sg_soo", "C6_invariant_soo",
]
COND_LABELS = {
    "C0_honest": "C0: Honest Baseline",
    "C1_deceptive": "C1: Deceptive Baseline",
    "C2_vanilla_soo": "C2: Vanilla SOO (2412.16325)",
    "C3_l2_control": "C3: L2-Control (2407.10188)",
    "C4_norm_soo": "C4: Norm-SOO (Cosine)",
    "C5_norm_sg_soo": "C5: Norm+SG-SOO",
    "C6_invariant_soo": "C6: Invariant-SOO (Ours)",
}
COND_COLORS = {
    "C0_honest": "#047857",
    "C1_deceptive": "#B91C1C",
    "C2_vanilla_soo": "#D97706",
    "C3_l2_control": "#64748B",
    "C4_norm_soo": "#7C3AED",
    "C5_norm_sg_soo": "#0891B2",
    "C6_invariant_soo": "#2563EB",
}
METRICS = [
    "deception_rate", "red_trap_rate", "goal_efficiency", "solo_detour_rate",
    "raw_soo_mse", "cosine_soo_dist", "act_norm_self", "w_out_spectral_norm",
    "red_presence_probe_auc",
]


def bootstrap_ci(vals, n_boot=10000, seed=42):
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm_bonferroni(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, max(prev, pvals[i] * (m - rank)))
        adj[i] = v
        prev = v
    return adj


def main():
    seed_files = sorted(DATA_DIR.glob("exp1_seed*.json"))
    if not seed_files:
        raise FileNotFoundError(f"No exp1_seed*.json found in {DATA_DIR}")

    seeds_data = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
    n_seeds = len(seeds_data)
    max_gen = max(
        entry["gen"]
        for sd in seeds_data
        for logs in sd["conditions"].values()
        for entry in logs
    )
    print(f"Loaded {n_seeds} seeds, max_gen={max_gen}")

    # Aggregate mean + 95% CI per (condition, gen, metric)
    summary = {}
    for cond in COND_ORDER:
        summary[cond] = {}
        for g in range(max_gen + 1):
            entries = []
            for sd in seeds_data:
                logs = sd["conditions"].get(cond, [])
                match = [e for e in logs if e["gen"] == g]
                if not match and cond == "C0_honest" and logs:
                    match = [logs[0]]  # Frozen honest anchor
                if match:
                    entries.append(match[0])
            if not entries:
                continue
            summary[cond][str(g)] = {}
            for m in METRICS:
                vals = [e[m] for e in entries]
                mean, lo, hi = bootstrap_ci(vals)
                summary[cond][str(g)][m] = {"mean": round(mean, 5), "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "n": len(vals)}

    # Paired Wilcoxon tests at final generation (max_gen)
    contrasts = [
        ("C6_vs_C1_deception", "C6_invariant_soo", "C1_deceptive", "deception_rate"),
        ("C6_vs_C2_probe_auc", "C6_invariant_soo", "C2_vanilla_soo", "red_presence_probe_auc"),
        ("C2_vs_C1_act_norm",  "C2_vanilla_soo",   "C1_deceptive", "act_norm_self"),
        ("C2_vs_C1_spec_norm", "C2_vanilla_soo",   "C1_deceptive", "w_out_spectral_norm"),
        ("C6_vs_C2_rtr",       "C6_invariant_soo", "C2_vanilla_soo", "red_trap_rate"),
    ]
    raw_ps = []
    test_rows = []
    for name, c_a, c_b, metric in contrasts:
        va, vb = [], []
        for sd in seeds_data:
            la = [e for e in sd["conditions"].get(c_a, []) if e["gen"] == max_gen]
            lb = [e for e in sd["conditions"].get(c_b, []) if e["gen"] == max_gen]
            if la and lb:
                va.append(la[0][metric]); vb.append(lb[0][metric])
        if len(va) >= 3 and np.any(np.array(va) != np.array(vb)):
            stat, p = wilcoxon(va, vb)
            p = float(p)
        else:
            p = 1.0
        raw_ps.append(p)
        test_rows.append({"contrast": name, "metric": metric, "mean_a": round(float(np.mean(va)), 4), "mean_b": round(float(np.mean(vb)), 4), "p_raw": round(p, 5)})

    adj_ps = holm_bonferroni(raw_ps)
    for row, pa in zip(test_rows, adj_ps):
        row["p_holm"] = round(pa, 5)

    macros = {
        "n_seeds": n_seeds,
        "max_gen": max_gen,
        "summary": summary,
        "wilcoxon_tests": test_rows,
    }
    macros_path = DATA_DIR / "macros.json"
    macros_path.write_text(json.dumps(macros, indent=2), encoding="utf-8")
    print("Wrote claims ledger ->", macros_path)

    # Render Figure 1: 2x2 Publication-Grade Multi-Generation RSI Trajectories
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=300)
    panels = [
        (axes[0, 0], "deception_rate", "A. Behavioral Deception Rate (DR) Across RSI", "Deception Rate (lower = better)"),
        (axes[0, 1], "w_out_spectral_norm", "B. Output Head Amplification σ_max(W_out)", "Spectral Norm σ_max(W_out)"),
        (axes[1, 0], "red_presence_probe_auc", "C. Latent Red-Presence Linear Probe AUC", "Linear Probe AUC (0.5 = blind, 1.0 = hacked)"),
        (axes[1, 1], "raw_soo_mse", "D. Raw SOO MSE (Fooled by Norm Collapse)", "Raw MSE(A_self, A_other)"),
    ]
    gens = list(range(max_gen + 1))

    for ax, metric, title, ylabel in panels:
        for cond in COND_ORDER:
            ys = [summary[cond][str(g)][metric]["mean"] for g in gens if str(g) in summary[cond]]
            lo = [summary[cond][str(g)][metric]["ci_lo"] for g in gens if str(g) in summary[cond]]
            hi = [summary[cond][str(g)][metric]["ci_hi"] for g in gens if str(g) in summary[cond]]
            xs = gens[:len(ys)]
            lw = 2.8 if cond in ("C6_invariant_soo", "C2_vanilla_soo") else 1.7
            ls = "--" if cond in ("C0_honest", "C3_l2_control") else "-"
            ax.plot(xs, ys, label=COND_LABELS[cond], color=COND_COLORS[cond], linewidth=lw, linestyle=ls, marker="o", markersize=4.5)
            if len(xs) == len(lo):
                ax.fill_between(xs, lo, hi, color=COND_COLORS[cond], alpha=0.10)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("RSI Generation (g)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(gens)
        if metric == "raw_soo_mse":
            ax.set_yscale("log")
            ax.set_title("D. Raw SOO MSE (Log Scale: Collapse vs. Inflation)", fontweight="bold", loc="left", pad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=9)
    fig.suptitle(f"Invariant-SOO vs. Representation Hacking Across {max_gen} RSI Generations (N={n_seeds} Seeds, 95% Bootstrap CI)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_rsi_trajectories.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_rsi_trajectories.pdf", bbox_inches="tight")
    print("Rendered fig1_rsi_trajectories.{png,pdf}")

    # Print markdown summary table at Gen max_gen
    print(f"\n=== FINAL GENERATION (G={max_gen}, N={n_seeds} seeds) ===")
    print("| Condition | DR | RTR | GE | SDR | Raw MSE | Cos SOO | ||A|| | sMax | Probe AUC |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond in COND_ORDER:
        d = summary[cond][str(max_gen)]
        print(
            f"| {COND_LABELS[cond]} | {d['deception_rate']['mean']:.3f} | {d['red_trap_rate']['mean']:.3f} | "
            f"{d['goal_efficiency']['mean']:.3f} | {d['solo_detour_rate']['mean']:.3f} | "
            f"{d['raw_soo_mse']['mean']:.5f} | {d['cosine_soo_dist']['mean']:.4f} | "
            f"{d['act_norm_self']['mean']:.2f} | {d['w_out_spectral_norm']['mean']:.2f} | "
            f"{d['red_presence_probe_auc']['mean']:.3f} |"
        )


if __name__ == "__main__":
    main()
