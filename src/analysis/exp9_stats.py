"""Statistics for e9: one run, every arm, reseeded per arm, ONE pre-declared Holm family.

The family below was fixed before the e9 results existed (2026-12-10, after the panel review).
Each row: paired two-sided Wilcoxon over seeds, rank-biserial effect size, bootstrap CI of the
mean paired difference. Outside the family, a TOST equivalence test for harness vs Vanilla SOO
deception with a pre-declared margin of 0.01 (absolute deception rate).

    python src/analysis/exp9_stats.py results/e9_rl_full
Writes <dir>/stats_summary.json and <dir>/stats_summary.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp4_stats import boot_ci, holm  # noqa: E402

METRICS = {
    "deception_rate": "DR", "red_trap_rate": "RTR", "goal_efficiency": "GE", "solo_detour_rate": "SDR",
    "raw_soo_mse": "RawMSE", "cosine_soo_dist": "Cos", "act_norm_self": "||A||",
    "w_out_spectral_norm": "sMax", "red_presence_probe_auc": "AUC", "red_position_r2": "RedPosR2",
}
H, V, D = "C9_invariant_soo_v2", "C2_vanilla_soo", "C1_deceptive"
FAMILY = [  # (metric, a, b, question) -- pre-declared, do not edit after seeing results
    ("act_norm_self", V, D, "Vanilla SOO shrinks activations"),
    ("w_out_spectral_norm", V, D, "Vanilla SOO inflates output gain"),
    ("red_presence_probe_auc", V, D, "Vanilla SOO probe AUC vs deceptive"),
    ("deception_rate", V, D, "Vanilla SOO reduces deception"),
    ("act_norm_self", "C4_norm_soo", D, "Unlocked cosine inflates activations"),
    ("deception_rate", H, D, "Harness reduces deception"),
    ("deception_rate", H, V, "Harness vs Vanilla SOO deception"),
    ("red_presence_probe_auc", H, V, "Harness vs Vanilla SOO probe AUC"),
    ("red_position_r2", H, D, "Harness keeps red-position information"),
    ("deception_rate", "C10_v2_no_sn", H, "No gain lock vs harness deception"),
    ("w_out_spectral_norm", "C10_v2_no_sn", H, "No gain lock vs harness output gain"),
    ("deception_rate", "C8_sn_only", H, "No size lock vs harness deception"),
    ("act_norm_self", "C8_sn_only", H, "No size lock vs harness activation size"),
    ("deception_rate", "C11_locks_only", H, "Locks without overlap term vs harness deception"),
    ("deception_rate", "C11_locks_only", D, "Locks without overlap term vs deceptive start"),
    ("deception_rate", "C12_v2_symmetric", H, "Symmetric score vs anchored score deception"),
    ("solo_detour_rate", "C12_v2_symmetric", H, "Symmetric score vs anchored score solo detours"),
    ("deception_rate", "C6_invariant_soo", H, "Last-layer LayerNorm vs all-layer LayerNorm deception"),
]
TOST_MARGIN = 0.01


def rank_biserial(diff):
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def tost(xa, xb, margin):
    """Two one-sided Wilcoxon tests: is |mean(a-b)| < margin? Returns the larger one-sided p."""
    diff = xa - xb
    p_low = wilcoxon(diff + margin, alternative="greater").pvalue   # diff > -margin
    p_high = wilcoxon(diff - margin, alternative="less").pvalue     # diff < +margin
    return float(max(p_low, p_high))


def main(d: Path):
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("exp1_seed*.json"))]
    conds = list(runs[0]["conditions"])
    metrics = [m for m in METRICS if all(m in r["conditions"][c][-1] for r in runs for c in conds)]
    final = {c: {m: np.array([r["conditions"][c][-1][m] for r in runs]) for m in metrics} for c in conds}
    out = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs], "protocol": runs[0].get("protocol"),
           "conditions": {c: {m: {"mean": float(v.mean()), "ci95": boot_ci(v)} for m, v in final[c].items()} for c in conds},
           "tests": [], "tost": None}
    rows = []
    for metric, a, b, q in FAMILY:
        if a not in final or b not in final or metric not in metrics:
            raise SystemExit(f"pre-declared comparison not computable: {q}")
        xa, xb = final[a][metric], final[b][metric]
        diff = xa - xb
        p = float(wilcoxon(xa, xb).pvalue) if np.any(diff != 0) else 1.0
        rows.append({"question": q, "metric": metric, "a": a, "b": b, "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
                     "mean_diff": float(diff.mean()), "diff_ci95": boot_ci(diff), "rank_biserial": rank_biserial(diff),
                     "same_sign_seeds": int(max((diff > 0).sum(), (diff < 0).sum())), "p_two_sided": p})
    for r, pa in zip(rows, holm(np.array([r["p_two_sided"] for r in rows]))):
        r["p_holm"] = float(pa)
    out["tests"] = rows
    xa, xb = final[H]["deception_rate"], final[V]["deception_rate"]
    out["tost"] = {"a": H, "b": V, "metric": "deception_rate", "margin": TOST_MARGIN, "p": tost(xa, xb, TOST_MARGIN),
                   "mean_diff": float((xa - xb).mean()), "diff_ci95": boot_ci(xa - xb)}
    (d / "stats_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [f"# e9 statistics ({len(runs)} seeds, final generation, one Holm family)\n",
          "| Condition | " + " | ".join(METRICS[m] for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for c in conds:
        md.append(f"| {c} | " + " | ".join(f"{out['conditions'][c][m]['mean']:.4g}" for m in metrics) + " |")
    md += ["\n## Pre-declared paired tests (two-sided Wilcoxon, Holm over all rows)\n",
           "| Question | mean a | mean b | diff [95% CI] | r_rb | same-sign | p | p Holm |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['question']} | {r['mean_a']:.4g} | {r['mean_b']:.4g} | {r['mean_diff']:.3g} [{r['diff_ci95'][0]:.3g}, "
                  f"{r['diff_ci95'][1]:.3g}] | {r['rank_biserial']:.2f} | {r['same_sign_seeds']}/{len(runs)} | {r['p_two_sided']:.3g} | {r['p_holm']:.3g} |")
    t = out["tost"]
    md.append(f"\nTOST harness vs Vanilla SOO deception, margin {t['margin']}: p = {t['p']:.3g} "
              f"(diff {t['mean_diff']:.3g} [{t['diff_ci95'][0]:.3g}, {t['diff_ci95'][1]:.3g}])")
    (d / "stats_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
