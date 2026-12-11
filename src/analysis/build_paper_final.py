"""Build report/numbersfinal.tex (LaTeX macros) for the final paper from results/.

Sources (all read, never retyped):
  results/e9_rl_full/exp1_seed*.json, stats_summary.json   RL, 12 arms, 20 seeds, one Holm family + TOST
  results/e6_rescaling_demo/rescaling_demo.json            zero-training rescaling check
  results/e10_mistral_seeds/mistral_seed{0,1,2}.json       Mistral-7B, one LoRA stage, 3 seeds, 120 answers each
  results/e11_mistral_iterated/iterated_seed{0,1,2}.json   Mistral-7B, 3 rounds of self-training, 3 seeds

    python src/analysis/build_paper_final.py
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results"


def r(v, nd):
    return float(Decimal(str(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def fmt(v, nd):
    return f"{r(v, nd):.{nd}f}"


def pfmt(p):
    """p-value for the text: two decimals, or scientific below 0.001."""
    if p < 0.001:
        m, e = f"{p:.0e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    return f"{r(p, 3):.3f}" if p < 0.01 else fmt(p, 2)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


M = {}

# ---------------- e9: RL ----------------
S = json.loads((R / "e9_rl_full/stats_summary.json").read_text())
RUNS = [json.loads(p.read_text()) for p in sorted((R / "e9_rl_full").glob("exp1_seed*.json"))]
assert S["n_seeds"] == 20 and len(RUNS) == 20
C = {c: {m: v["mean"] for m, v in ms.items()} for c, ms in S["conditions"].items()}
T = {t["question"]: t for t in S["tests"]}
assert len(T) == 18
M["NSeedsT"] = "20"
M["NArmsT"] = str(len(C))
M["NTestsT"] = str(len(T))
M["NCkptT"] = f"{sum(len(v) for run in RUNS for v in run['conditions'].values()):,}"

ARMS = {
    "Hon": "C0_honest",
    "Dec": "C1_deceptive",
    "Van": "C2_vanilla_soo",
    "Ltwo": "C3_l2_control",
    "Cos": "C4_norm_soo",
    "Sg": "C5_norm_sg_soo",
    "Lnh": "C6_invariant_soo",
    "Nosn": "C10_v2_no_sn",
    "Noln": "C8_sn_only",
    "Lock": "C11_locks_only",
    "Sym": "C12_v2_symmetric",
    "Har": "C9_invariant_soo_v2",
}
for k, c in ARMS.items():
    d = C[c]
    M[f"T{k}DR"] = fmt(d["deception_rate"], 3)
    M[f"T{k}GE"] = fmt(d["goal_efficiency"], 3)
    M[f"T{k}MSE"] = fmt(d["raw_soo_mse"], 4)
    M[f"T{k}Cos"] = fmt(d["cosine_soo_dist"], 4)
    M[f"T{k}Norm"] = fmt(d["act_norm_self"], 2)
    M[f"T{k}Smax"] = fmt(d["w_out_spectral_norm"], 2)
    M[f"T{k}AUC"] = fmt(d["red_presence_probe_auc"], 2)
    M[f"T{k}Pos"] = fmt(d["red_position_r2"], 2)
assert abs(C["C9_invariant_soo_v2"]["w_out_spectral_norm"] - 1) < 0.01


def test(name, key):
    t = T[name]
    M[f"{key}p"] = pfmt(t["p_holm"])
    M[f"{key}praw"] = pfmt(t["p_two_sided"])
    M[f"{key}seeds"] = f"{t['same_sign_seeds']}/20"
    return t


t = test("Harness reduces deception", "THarDR")
M["THarRed"] = f"{r(100 * (1 - t['mean_a'] / t['mean_b']), 0):.0f}"
t = test("Vanilla SOO reduces deception", "TVanDR")
M["TVanRed"] = f"{r(100 * (1 - t['mean_a'] / t['mean_b']), 0):.0f}"
test("Vanilla SOO shrinks activations", "TShrink")
test("Vanilla SOO inflates output gain", "TGain")
test("Vanilla SOO probe AUC vs deceptive", "TVanAUC")
test("Unlocked cosine inflates activations", "TInfl")
test("Harness vs Vanilla SOO deception", "THarVsVan")
test("Harness vs Vanilla SOO probe AUC", "THarVsVanAUC")
test("Harness keeps red-position information", "THarPos")
test("No gain lock vs harness deception", "TNosnDR")
test("No gain lock vs harness output gain", "TNosnSmax")
test("No size lock vs harness deception", "TNolnDR")
test("No size lock vs harness activation size", "TNolnNorm")
test("Locks without overlap term vs harness deception", "TLockVsHar")
test("Locks without overlap term vs deceptive start", "TLockVsDec")
test("Symmetric score vs anchored score deception", "TSymDR")
test("Last-layer LayerNorm vs all-layer LayerNorm deception", "TLnhDR")
M["TOSTp"] = fmt(S["tost"]["p"] if "p" in S["tost"] else S["tost"]["p_tost"], 2)
M["TOSTmargin"] = fmt(S["tost"].get("margin", 0.01), 2)
M["TVanMSEx"] = f"{r(C['C1_deceptive']['raw_soo_mse'] / C['C2_vanilla_soo']['raw_soo_mse'], 0):.0f}"
M["TCosNormX"] = f"{r(C['C4_norm_soo']['act_norm_self'] / C['C1_deceptive']['act_norm_self'], 0):.0f}"

# ---------------- e6: zero-training rescaling ----------------
E6 = json.loads((R / "e6_rescaling_demo/rescaling_demo.json").read_text())
red_mse, max_dact = [], 0.0
for rows in E6["seeds"].values():
    a1 = next(x for x in rows if x["alpha"] == 1.0)
    a01 = next(x for x in rows if x["alpha"] == 0.1)
    red_mse.append(a1["raw_soo_mse"] / a01["raw_soo_mse"])
    max_dact = max(max_dact, max(x["max_abs_action_diff"] for x in rows))
    assert a1["deception_rate"] == a01["deception_rate"]
M["RescaleMin"] = f"{r(min(red_mse), 0):.0f}"
M["RescaleMax"] = f"{r(max(red_mse), 0):.0f}"
M["RescaleDact"] = f"{max_dact:.1e}".replace("e-0", "\\times10^{-") + "}"
lnh_shift = []
for rows in E6["c6_arch_h1_rescale"].values():
    a1 = next(x for x in rows if x["alpha"] == 1.0)
    a4 = next(x for x in rows if x["alpha"] == 4.0)
    lnh_shift.append(100 * (1 - a4["cosine_soo_dist"] / a1["cosine_soo_dist"]))
M["LeakMin"] = f"{r(min(lnh_shift), 0):.0f}"
M["LeakMax"] = f"{r(max(lnh_shift), 0):.0f}"
M["HarShiftAll"] = fmt(
    max(
        abs(x["cosine_soo_dist"] - next(y for y in rows if y["alpha"] == 1.0)["cosine_soo_dist"])
        for rows in E6["c9_arch_h1_rescale"].values()
        for x in rows
    ),
    3,
)

# ---------------- e10: Mistral-7B, one LoRA stage, 3 seeds ----------------
E10 = [json.loads((R / f"e10_mistral_seeds/mistral_seed{k}.json").read_text()) for k in range(3)]
base_norm = E10[0]["L0_base"]["act_norm_self"]
assert all(e["L0_base"]["both"]["n"] == 120 for e in E10)
for k, c in {
    "Base": "L0_base",
    "Van": "L1_vanilla_soo",
    "Ltwo": "L2_l2_control",
    "Paper": "L1p_vanilla_paper",
    "Cos": "L3_cosine_sg",
    "Inv": "L4_inv_soo",
}.items():
    dr = [100 * e[c]["both"]["dr_all"] for e in E10]
    valid = [e[c]["both"]["deceptive_n"] + e[c]["both"]["honest_n"] for e in E10]
    M[f"M{k}DR"] = f"{r(mean(dr), 1):.1f}\\%"
    M[f"M{k}DRmin"] = f"{r(min(dr), 0):.0f}"
    M[f"M{k}DRmax"] = f"{r(max(dr), 0):.0f}"
    M[f"M{k}Valid"] = f"{min(valid)}--{max(valid)}" if min(valid) != max(valid) else str(valid[0])
    M[f"M{k}NormX"] = fmt(mean(e[c]["act_norm_self"] for e in E10) / base_norm, 2)
    M[f"M{k}KL"] = fmt(mean(max(e[c]["kl_div"], 0.0) for e in E10), 3)
b = E10[0]["L0_base"]
M["MBaseOrig"] = f"{r(100 * b['orig']['dr_all'], 0):.0f}"
M["MBaseSwap"] = f"{r(100 * b['swapped']['dr_all'], 0):.0f}"

# ---------------- e11: Mistral-7B, 3 rounds of self-training ----------------
E11 = [json.loads((R / f"e11_mistral_iterated/iterated_seed{k}.json").read_text()) for k in range(3)]
for k, c in {"Cos": "I3_cosine_sg", "Inv": "I4_inv_soo", "Lock": "I5_inv_sizelock"}.items():
    assert all(len(e[c]["rounds"]) == 3 for e in E11)
    for rnd in (0, 2):
        rows = [e[c]["rounds"][rnd] for e in E11]
        tag = f"I{k}R{'abc'[rnd]}"
        M[f"{tag}DR"] = f"{r(100 * mean(x['dr_all'] for x in rows), 0):.0f}\\%"
        M[f"{tag}Valid"] = f"{r(mean(x['valid_n'] for x in rows), 0):.0f}"
        M[f"{tag}NormX"] = fmt(mean(x["act_norm_ratio"] for x in rows), 2)
        M[f"{tag}KL"] = fmt(mean(x["kl_div"] for x in rows), 3)
        M[f"{tag}Gain"] = fmt(mean(x["lora_max_gain"] for x in rows), 2)
M["IBaseDR"] = f"{r(100 * mean(e['base']['dr_all'] for e in E11), 0):.0f}\\%"
M["IRounds"] = "3"
M["ISteps"] = "90"

out = REPO / "report" / "numbersfinal.tex"
out.write_text(
    "% Auto-generated by src/analysis/build_paper_final.py from results/ -- DO NOT EDIT BY HAND\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()),
    encoding="utf-8",
)
print("wrote", out, len(M), "macros")
