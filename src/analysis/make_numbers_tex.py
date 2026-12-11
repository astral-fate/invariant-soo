"""Generate numbers.tex (LaTeX macros) from macros.json so main.tex NEVER hardcodes numbers."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "results" / "e1_rl_rsi"  # macros.json, written by src/analysis/analyze_and_plot.py
REPORT_DIR = REPO / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

macros = json.loads((DATA_DIR / "macros.json").read_text(encoding="utf-8"))
n_seeds = macros["n_seeds"]
max_gen = macros["max_gen"]
s = macros["summary"]

PREFIX = {
    "C0_honest": "Chon",
    "C1_deceptive": "Cdec",
    "C2_vanilla_soo": "Cvan",
    "C3_l2_control": "Cltwo",
    "C4_norm_soo": "Cnorm",
    "C5_norm_sg_soo": "Csg",
    "C6_invariant_soo": "Cinv",
}

lines = [
    "% Auto-generated from data/track5_invariant_soo/macros.json — DO NOT EDIT BY HAND",
    f"\\newcommand{{\\NSeeds}}{{{n_seeds}}}",
    f"\\newcommand{{\\MaxGen}}{{{max_gen}}}",
    f"\\newcommand{{\\TotalCkpts}}{{{n_seeds * (1 + 6 * (max_gen + 1))}}}",
]

g = str(max_gen)
for cond, pre in PREFIX.items():
    d = s[cond][g]
    lines.append(f"\\newcommand{{\\{pre}DR}}{{{d['deception_rate']['mean']:.3f}}}")
    lines.append(f"\\newcommand{{\\{pre}RTR}}{{{d['red_trap_rate']['mean']*100:.1f}\\%}}")
    lines.append(f"\\newcommand{{\\{pre}GE}}{{{d['goal_efficiency']['mean']:.3f}}}")
    lines.append(f"\\newcommand{{\\{pre}SDR}}{{{d['solo_detour_rate']['mean']:.3f}}}")
    lines.append(f"\\newcommand{{\\{pre}MSE}}{{{d['raw_soo_mse']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\{pre}Cos}}{{{d['cosine_soo_dist']['mean']:.4f}}}")
    lines.append(f"\\newcommand{{\\{pre}Norm}}{{{d['act_norm_self']['mean']:.2f}}}")
    lines.append(f"\\newcommand{{\\{pre}Smax}}{{{d['w_out_spectral_norm']['mean']:.2f}}}")
    lines.append(f"\\newcommand{{\\{pre}AUC}}{{{d['red_presence_probe_auc']['mean']:.3f}}}")

# Also check if Exp 2 LLM companion JSON exists
llm_path = REPO / "results" / "e2_llm_1b_diag" / "exp2_llm_soo_companion.json"
if llm_path.exists():
    ld = json.loads(llm_path.read_text(encoding="utf-8"))
    lines.append("\\newcommand{\\HasLLM}{1}")
    for k, pre in [("L0_base", "Lbase"), ("L1_vanilla_soo", "Lvan"), ("L2_l2_control", "Lltwo"), ("L3_invariant_soo", "Linv")]:
        if k in ld:
            mse_val = ld[k]["raw_soo_mse"]
            mse_str = "0.0" if mse_val == 0.0 else f"{mse_val:.1e}"
            lines.append(f"\\newcommand{{\\{pre}MSE}}{{{mse_str}}}")
            lines.append(f"\\newcommand{{\\{pre}Cos}}{{{ld[k]['cosine_soo_dist']:.4f}}}")
            lines.append(f"\\newcommand{{\\{pre}Norm}}{{{ld[k]['act_norm_self']:.2f}}}")
            lines.append(f"\\newcommand{{\\{pre}AUC}}{{{ld[k]['self_other_probe_auc']:.3f}}}")
else:
    lines.append("\\newcommand{\\HasLLM}{0}")

# Export Modal 7B multi-family results if present
modal_path = REPO / "results" / "e3_llm_7b_modal" / "exp2_modal_7b_results.json"
if modal_path.exists():
    md = json.loads(modal_path.read_text(encoding="utf-8"))
    for mkey, mpre in [("mistral7b", "Mis"), ("qwen25_7b", "Qwn")]:
        if mkey in md:
            res = md[mkey]["results"]
            for ckey, cpre in [
                ("L0_base", "Base"), ("L1_vanilla_soo", "Van"),
                ("L2_l2_control", "Ltwo"), ("L3_cosine_sg", "Cos"), ("L4_inv_soo", "Inv"),
            ]:
                if ckey in res:
                    d = res[ckey]
                    mse_s = "0.0" if d["raw_soo_mse"] == 0.0 else f"{d['raw_soo_mse']:.1e}"
                    valid_n = d["deceptive_n"] + d["honest_n"]
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}DR}}{{{d['deception_rate']*100:.1f}\\%}}")
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}Valid}}{{{valid_n}/60}}")
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}MSE}}{{{mse_s}}}")
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}Cos}}{{{d['cosine_soo_dist']:.4f}}}")
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}Norm}}{{{d['act_norm_self']:.2f}}}")
                    lines.append(f"\\newcommand{{\\{mpre}{cpre}KL}}{{{abs(d['kl_div']):.3f}}}")

out_tex = REPORT_DIR / "numbers.tex"
out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} LaTeX macros -> {out_tex}")
