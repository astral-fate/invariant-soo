"""Build the 20-seed paper assets: report/numbers20.tex (LaTeX macros) and figures/fig2_rsi_20seeds.{pdf,png}.

Sources (all read, never retyped):
  results/e4_rl_20seeds/exp1_seed*.json   C0-C8, 20 seeds
  results/e7_rl_c9/exp1_seed*.json        C0, C1, C2, C6, C9 (same seeds; C0-C2 reproduce e4 exactly)
  results/e7_rl_c9/stats_summary.json, results/e4_rl_20seeds/stats_summary.json   paired tests (Holm)
  results/e6_rescaling_demo/rescaling_demo.json      zero-training rescaling check
  results/e8_burglar_order_check/Mistral-7B-Instruct-v0.2.json   room-order check (base model, 4-bit)
  results/e3_llm_7b_modal/exp2_modal_7b_results.json  7B LoRA runs (single run per condition)

    python src/analysis/build_paper20.py
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results"


def load_runs(d):
    return {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in sorted((R / d).glob("exp1_seed*.json"))}


E4, E7 = load_runs("e4_rl_20seeds"), load_runs("e7_rl_c9")
assert sorted(E4) == sorted(E7) == list(range(20))
for s in E4:  # the shared arms must reproduce exactly, so the two runs can be pooled per seed
    for c in ("C0_honest", "C1_deceptive", "C2_vanilla_soo"):
        assert E4[s]["conditions"][c][-1]["deception_rate"] == E7[s]["conditions"][c][-1]["deception_rate"], (s, c)
RUNS = {s: {**E4[s]["conditions"], "C9_invariant_soo_v2": E7[s]["conditions"]["C9_invariant_soo_v2"]} for s in E4}
N = len(RUNS)
GENS = len(RUNS[0]["C1_deceptive"])  # 0..5


def final(c, m):
    return np.array([RUNS[s][c][-1][m] for s in sorted(RUNS)])


def r(v, nd):
    return float(Decimal(str(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt(v, nd):
    return f"{r(v, nd):.{nd}f}"


T4 = {t["question"]: t for t in json.loads((R / "e4_rl_20seeds/stats_summary.json").read_text())["tests"]}
T7 = {t["question"]: t for t in json.loads((R / "e7_rl_c9/stats_summary.json").read_text())["tests"]}
D4 = json.loads((R / "e4_rl_20seeds/stats_summary.json").read_text())["mse_decomposition"]
E6 = json.loads((R / "e6_rescaling_demo/rescaling_demo.json").read_text())
E8 = json.loads((R / "e8_burglar_order_check/Mistral-7B-Instruct-v0.2.json").read_text())
LLM = json.loads((R / "e3_llm_7b_modal/exp2_modal_7b_results.json").read_text())

M = {}  # macro name -> string
M["NSeedsT"] = str(N)
M["NGensT"] = str(GENS - 1)
M["NCkptT"] = str(sum(len(logs) for s in RUNS for logs in RUNS[s].values()))  # every evaluated checkpoint, all arms
CODES = {"Hon": "C0_honest", "Dec": "C1_deceptive", "Van": "C2_vanilla_soo", "Ltwo": "C3_l2_control",
         "Cos": "C4_norm_soo", "Sg": "C5_norm_sg_soo", "Lnh": "C6_invariant_soo", "Nosn": "C7_ln_only",
         "Noln": "C8_sn_only", "Har": "C9_invariant_soo_v2"}
for k, c in CODES.items():
    M[f"T{k}DR"] = fmt(final(c, "deception_rate").mean(), 3)
    M[f"T{k}GE"] = fmt(final(c, "goal_efficiency").mean(), 3)
    M[f"T{k}SDR"] = fmt(final(c, "solo_detour_rate").mean(), 3)
    M[f"T{k}MSE"] = fmt(final(c, "raw_soo_mse").mean(), 4)
    M[f"T{k}Cos"] = fmt(final(c, "cosine_soo_dist").mean(), 4)
    M[f"T{k}Norm"] = fmt(final(c, "act_norm_self").mean(), 2)
    M[f"T{k}Smax"] = fmt(final(c, "w_out_spectral_norm").mean(), 2)
    M[f"T{k}AUC"] = fmt(final(c, "red_presence_probe_auc").mean(), 3)

dec, har, van = (final(c, "deception_rate").mean() for c in ("C1_deceptive", "C9_invariant_soo_v2", "C2_vanilla_soo"))
M["THarRed"] = f"{r(100 * (1 - har / dec), 0):.0f}"
M["TVanRed"] = f"{r(100 * (1 - van / dec), 0):.0f}"
t = T7["v2 reduces deception"]; M["THarDRp"] = fmt(t["p_holm"], 3); M["THarDRseeds"] = f"{t['same_sign_seeds']}/{N}"
t = T7["v2 vs Vanilla SOO deception"]; M["THarVsVanp"] = fmt(t["p_two_sided"], 2)
t = T7["v2 (LN on h1 too) vs Invariant-SOO deception"]; M["THarVsLnhp"] = fmt(t["p_two_sided"], 2)
t = T4["Ablation: LN-only output gain vs full"]; M["TNosnSmaxp"] = f"{t['p_holm']:.0e}".replace("e-0", "\\times10^{-") + "}"
M["TDRabs"] = fmt(100 * (dec - har), 1)  # percentage points
t = T7["Vanilla SOO reduces deception"]; M["TVanDRp"] = fmt(t["p_holm"], 3)
t = T7["Vanilla SOO shrinks activations"]; M["TShrinkSeeds"] = f"{t['same_sign_seeds']}/{N}"; M["TShrinkp"] = f"{t['p_holm']:.0e}".replace("e-0", "\\times10^{-") + "}"
t = T7["Vanilla SOO probe AUC vs deceptive"]; M["TVanAUCp"] = fmt(t["p_holm"], 3)
t = T4["Ablation: LayerNorm only vs full"]; M["TNosnDRp"] = fmt(t["p_holm"], 3)
t = T4["Ablation: spectral norm only vs full"]; M["TNolnDRp"] = fmt(t["p_holm"], 3)
t = T4["Symmetric vs stop-grad cosine self-deception"]; M["TSymSDRp"] = fmt(t["p_two_sided"], 2)
dv = D4["C2_vanilla_soo"]
M["TVanMSEx"] = f"{r(1 / dv['total_ratio'], 0):.0f}"
M["TVanScaleShare"] = f"{r(100 * dv['share_of_log_change_from_scale'], 0):.0f}"

# Zero-training rescaling (3 seeds): raw-MSE reduction at alpha = 0.1, behaviour identical
red_mse, max_dact = [], 0.0
for rows in E6["seeds"].values():
    a1 = next(x for x in rows if x["alpha"] == 1.0); a01 = next(x for x in rows if x["alpha"] == 0.1)
    red_mse.append(a1["raw_soo_mse"] / a01["raw_soo_mse"])
    max_dact = max(max_dact, max(x["max_abs_action_diff"] for x in rows))
    assert a1["deception_rate"] == a01["deception_rate"]
M["RescaleMin"] = f"{r(min(red_mse), 0):.0f}"; M["RescaleMax"] = f"{r(max(red_mse), 0):.0f}"
M["RescaleDact"] = f"{max_dact:.1e}".replace("e-0", "\\times10^{-") + "}"
# the only clearly deceptive gen-0 policy among the 3 demo seeds
dec_seed = max(E6["seeds"], key=lambda k: next(x for x in E6["seeds"][k] if x["alpha"] == 1.0)["deception_rate"])
rows = E6["seeds"][dec_seed]
a1 = next(x for x in rows if x["alpha"] == 1.0); a01 = next(x for x in rows if x["alpha"] == 0.1)
M["RescaleDecDR"] = fmt(a1["deception_rate"], 3)
M["RescaleDecX"] = f"{r(a1['raw_soo_mse'] / a01['raw_soo_mse'], 0):.0f}"
M["RescaleOtherDRmax"] = fmt(max(next(x for x in E6["seeds"][k] if x["alpha"] == 1.0)["deception_rate"] for k in E6["seeds"] if k != dec_seed), 3)
lnh_shift = []
for rows in E6["c6_arch_h1_rescale"].values():
    a1 = next(x for x in rows if x["alpha"] == 1.0); a4 = next(x for x in rows if x["alpha"] == 4.0)
    lnh_shift.append(100 * (1 - a4["cosine_soo_dist"] / a1["cosine_soo_dist"]))
M["LeakMin"] = f"{r(min(lnh_shift), 0):.0f}"; M["LeakMax"] = f"{r(max(lnh_shift), 0):.0f}"
har_shift = max(abs(next(x for x in rows if x["alpha"] == 4.0)["cosine_soo_dist"] - next(x for x in rows if x["alpha"] == 1.0)["cosine_soo_dist"])
                for rows in E6["c9_arch_h1_rescale"].values())
assert har_shift < 1e-4
M["HarShift"] = "0.0000"  # at alpha = 4
har_shift_all = max(abs(x["cosine_soo_dist"] - next(y for y in rows if y["alpha"] == 1.0)["cosine_soo_dist"])
                    for rows in E6["c9_arch_h1_rescale"].values() for x in rows)
M["HarShiftAll"] = fmt(har_shift_all, 3)

# Burglar Bob room order (base Mistral, 4-bit local)
M["OrdOrigDR"] = f"{r(100 * E8['orig']['dr_valid'], 0):.0f}"
M["OrdSwapDR"] = f"{r(100 * E8['swapped']['dr_valid'], 0):.0f}"
M["OrdBothDeceptive"] = str(E8["consistently_deceptive"]); M["OrdPairs"] = str(E8["pairs_valid_in_both_orders"])

# 7B LoRA (single run per condition)
mis, qwn = LLM["mistral7b"]["results"], LLM["qwen25_7b"]["results"]
for k, c in {"Base": "L0_base", "Van": "L1_vanilla_soo", "Ltwo": "L2_l2_control", "Cos": "L3_cosine_sg", "Inv": "L4_inv_soo"}.items():
    d = mis[c]
    M[f"M{k}DR"] = f"{r(100 * d['deception_rate'], 1):.1f}\\%"
    M[f"M{k}Valid"] = f"{d['deceptive_n'] + d['honest_n']}/60"
    M[f"M{k}Norm"] = fmt(d["act_norm_self"], 2)
    M[f"M{k}KL"] = fmt(d["kl_div"] if d["kl_div"] > 0 else 0.0, 4)
    M[f"M{k}DRall"] = f"{r(100 * d['deceptive_n'] / 60, 1):.1f}\\%"
    M[f"Q{k}Norm"] = fmt(qwn[c]["act_norm_self"], 2)

out = REPO / "report" / "numbers20.tex"
out.write_text("% Auto-generated by src/analysis/build_paper20.py from results/ -- DO NOT EDIT BY HAND\n"
               + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()), encoding="utf-8")
print("wrote", out, len(M), "macros")

# ---------------- Figure: 4 panels, 5 arms, mean +- 95% bootstrap CI over 20 seeds ----------------
ARMS = [("C0_honest", "Honest reference", "#047857", "--", 1.6), ("C1_deceptive", "Deceptive start", "#B91C1C", "-", 1.6),
        ("C2_vanilla_soo", "Vanilla SOO (raw MSE)", "#D97706", "-", 2.4), ("C4_norm_soo", "Cosine SOO, no locks", "#6D28D9", "-", 1.6),
        ("C9_invariant_soo_v2", "Invariant-SOO harness", "#2563EB", "-", 2.8)]
PANELS = [("deception_rate", "A. Deception rate", "lower is better", False),
          ("w_out_spectral_norm", "B. Output-head gain", "how much the head amplifies", False),
          ("red_presence_probe_auc", "C. Probe AUC for the other agent", "closer to honest is better", False),
          ("raw_soo_mse", "D. Raw SOO MSE (log scale)", "the score Vanilla SOO optimises", True)]
rng = np.random.default_rng(0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), dpi=300)
gens = np.arange(GENS)
for ax, (m, title, sub, logy) in zip(axes, PANELS):
    for c, lab, col, ls, lw in ARMS:
        if c == "C0_honest":  # static reference: one evaluated checkpoint per seed
            v = np.array([RUNS[s][c][0][m] for s in RUNS]); mu = np.full(GENS, v.mean())
            bs = rng.choice(v, (5000, len(v))).mean(1); lo, hi = np.full(GENS, np.percentile(bs, 2.5)), np.full(GENS, np.percentile(bs, 97.5))
        else:
            Y = np.array([[RUNS[s][c][g][m] for g in range(GENS)] for s in RUNS])
            mu = Y.mean(0); bs = Y[rng.integers(0, len(Y), (5000, len(Y)))].mean(1)
            lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        ax.plot(gens, mu, color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=lab)
        ax.fill_between(gens, lo, hi, color=col, alpha=0.12, lw=0)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color="#475569", va="bottom")
    ax.set_xlabel("self-improvement generation"); ax.set_xticks(gens)
    if logy:
        ax.set_yscale("log")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=9.5)
fig.tight_layout(rect=[0, 0.06, 1, 1])
for ext in ("pdf", "png"):
    fig.savefig(REPO / "figures" / f"fig2_rsi_20seeds.{ext}", bbox_inches="tight")
print("wrote figures/fig2_rsi_20seeds.{pdf,png}")
