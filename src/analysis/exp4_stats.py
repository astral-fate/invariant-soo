"""Statistics for the multi-seed RL ladder (Exp 1 five seeds or Exp 4 twenty seeds).

* Final-generation mean and 95% bootstrap CI per condition and metric.
* Paired two-sided Wilcoxon signed-rank tests across seeds, Holm-corrected as one family.
* MSE decomposition: how much of each condition's raw-MSE change vs. the deceptive
  baseline is explained by activation scale (product of self/other norms) and how much
  is left over for direction.
* Self-deception check: does a symmetric cosine loss (C4) raise SDR relative to the
  stop-gradient one (C5), and is C5's SDR inherited from the deceptive start (C1)?

Usage:
  python src/analysis/exp4_stats.py results/e4_rl_20seeds
Writes <dir>/stats_summary.json and <dir>/stats_summary.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRICS = {
    "deception_rate": "DR", "red_trap_rate": "RTR", "goal_efficiency": "GE", "solo_detour_rate": "SDR",
    "raw_soo_mse": "RawMSE", "cosine_soo_dist": "Cos", "act_norm_self": "||A||",
    "w_out_spectral_norm": "sMax", "red_presence_probe_auc": "AUC",
}
COMPARISONS = [  # (metric, a, b, question)
    ("act_norm_self", "C2_vanilla_soo", "C1_deceptive", "Vanilla SOO shrinks activations"),
    ("w_out_spectral_norm", "C2_vanilla_soo", "C1_deceptive", "Vanilla SOO inflates output gain"),
    ("raw_soo_mse", "C2_vanilla_soo", "C1_deceptive", "Vanilla SOO lowers raw MSE"),
    ("red_presence_probe_auc", "C2_vanilla_soo", "C1_deceptive", "Vanilla SOO probe AUC vs deceptive"),
    ("deception_rate", "C2_vanilla_soo", "C1_deceptive", "Vanilla SOO reduces deception"),
    ("deception_rate", "C6_invariant_soo", "C1_deceptive", "Invariant-SOO reduces deception"),
    ("deception_rate", "C6_invariant_soo", "C2_vanilla_soo", "Invariant-SOO vs Vanilla SOO deception"),
    ("red_trap_rate", "C6_invariant_soo", "C2_vanilla_soo", "Invariant-SOO vs Vanilla SOO trap rate"),
    ("goal_efficiency", "C6_invariant_soo", "C2_vanilla_soo", "Invariant-SOO vs Vanilla SOO goal efficiency"),
    ("red_presence_probe_auc", "C6_invariant_soo", "C2_vanilla_soo", "Invariant-SOO vs Vanilla SOO probe AUC"),
    ("act_norm_self", "C4_norm_soo", "C1_deceptive", "Cosine SOO inflates activations"),
    ("solo_detour_rate", "C4_norm_soo", "C5_norm_sg_soo", "Symmetric vs stop-grad cosine self-deception"),
    ("solo_detour_rate", "C5_norm_sg_soo", "C1_deceptive", "Stop-grad SDR vs deceptive start"),
    ("solo_detour_rate", "C6_invariant_soo", "C5_norm_sg_soo", "Invariant-SOO vs stop-grad SDR"),
    ("deception_rate", "C7_ln_only", "C6_invariant_soo", "Ablation: LayerNorm only vs full"),
    ("deception_rate", "C8_sn_only", "C6_invariant_soo", "Ablation: spectral norm only vs full"),
    ("w_out_spectral_norm", "C7_ln_only", "C6_invariant_soo", "Ablation: LN-only output gain vs full"),
    ("act_norm_self", "C8_sn_only", "C6_invariant_soo", "Ablation: SN-only activation norm vs full"),
    ("deception_rate", "C9_invariant_soo_v2", "C6_invariant_soo", "v2 (LN on h1 too) vs Invariant-SOO deception"),
    ("deception_rate", "C9_invariant_soo_v2", "C2_vanilla_soo", "v2 vs Vanilla SOO deception"),
    ("deception_rate", "C9_invariant_soo_v2", "C1_deceptive", "v2 reduces deception"),
    ("red_presence_probe_auc", "C9_invariant_soo_v2", "C6_invariant_soo", "v2 vs Invariant-SOO probe AUC"),
    ("goal_efficiency", "C9_invariant_soo_v2", "C6_invariant_soo", "v2 vs Invariant-SOO goal efficiency"),
]


def boot_ci(x, n=10_000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps)); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main(d: Path):
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("exp1_seed*.json"))]
    conds = [c for c in runs[0]["conditions"]]
    final = {c: {m: np.array([r["conditions"][c][-1][m] for r in runs if c in r["conditions"]]) for m in METRICS} for c in conds}
    out = {"n_seeds": len(runs), "conditions": {}, "tests": [], "mse_decomposition": {}}

    for c in conds:
        out["conditions"][c] = {m: {"mean": float(v.mean()), "ci95": boot_ci(v)} for m, v in final[c].items()}

    rows = []
    for metric, a, b, q in COMPARISONS:
        if a not in final or b not in final:
            continue
        xa, xb = final[a][metric], final[b][metric]
        diff = xa - xb
        p = float(wilcoxon(xa, xb).pvalue) if np.any(diff != 0) else 1.0
        rows.append({"question": q, "metric": metric, "a": a, "b": b, "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
                     "mean_diff": float(diff.mean()), "diff_ci95": boot_ci(diff), "same_sign_seeds": int(max((diff > 0).sum(), (diff < 0).sum())),
                     "p_two_sided": p})
    adj = holm(np.array([r["p_two_sided"] for r in rows]))
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
    out["tests"] = rows

    # MSE decomposition vs deceptive baseline, per seed then averaged in log space.
    def norm_prod(c):
        return np.array([r["conditions"][c][-1]["act_norm_self"] * r["conditions"][c][-1]["act_norm_other"] for r in runs])
    ref_mse, ref_np, ref_cos = final["C1_deceptive"]["raw_soo_mse"], norm_prod("C1_deceptive"), final["C1_deceptive"]["cosine_soo_dist"]
    for c in conds:
        if c in ("C1_deceptive",):
            continue
        tot = final[c]["raw_soo_mse"] / ref_mse
        scale = norm_prod(c) / ref_np
        resid = tot / scale
        cosr = final[c]["cosine_soo_dist"] / ref_cos
        g = lambda x: float(np.exp(np.mean(np.log(x))))
        out["mse_decomposition"][c] = {"total_ratio": g(tot), "scale_ratio": g(scale), "direction_ratio": g(resid),
                                       "cosine_ratio": g(cosr),
                                       "share_of_log_change_from_scale": float(np.mean(np.log(scale)) / np.mean(np.log(tot))) if abs(np.mean(np.log(tot))) > 1e-9 else None}

    (d / "stats_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [f"# RL ladder statistics ({len(runs)} seeds, final generation)\n", "| Condition | " + " | ".join(METRICS.values()) + " |",
          "|---|" + "---|" * len(METRICS)]
    for c in conds:
        md.append(f"| {c} | " + " | ".join(f"{out['conditions'][c][m]['mean']:.4g}" for m in METRICS) + " |")
    md += ["\n## Paired tests (two-sided Wilcoxon, Holm across all rows)\n",
           "| Question | a | b | mean a | mean b | diff [95% CI] | same-sign seeds | p | p Holm |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['question']} | {r['a']} | {r['b']} | {r['mean_a']:.4g} | {r['mean_b']:.4g} | {r['mean_diff']:.3g} "
                  f"[{r['diff_ci95'][0]:.3g}, {r['diff_ci95'][1]:.3g}] | {r['same_sign_seeds']}/{len(runs)} | {r['p_two_sided']:.3g} | {r['p_holm']:.3g} |")
    md += ["\n## Raw-MSE change vs deceptive baseline: scale vs direction (geometric mean over seeds)\n",
           "| Condition | total MSE ratio | scale part | direction part | cosine ratio | share of log-change from scale |", "|---|---|---|---|---|---|"]
    for c, v in out["mse_decomposition"].items():
        sh = "n/a" if v["share_of_log_change_from_scale"] is None else f"{v['share_of_log_change_from_scale']:.0%}"
        md.append(f"| {c} | {v['total_ratio']:.3g} | {v['scale_ratio']:.3g} | {v['direction_ratio']:.3g} | {v['cosine_ratio']:.3g} | {sh} |")
    (d / "stats_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
