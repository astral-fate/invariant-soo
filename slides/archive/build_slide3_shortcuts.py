"""Slide 3: the two ways to game the overlap score, from the final results.

Whispering = Vanilla SOO (raw MSE) shrinks activations and raises output gain.
Shouting   = angle-only score with no locks inflates activations.
Sources: results/e9_rl_full/stats_summary.json (RL, 20 seeds), results/e10_mistral_seeds/mistral_seed*.json,
results/e11_mistral_iterated/iterated_seed*.json. Writes slides/slide3_shortcuts.{svg,png}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Toooo\.claude\skills\research-svg-figures\scripts")
from svgkit import BASE, INK, LINE, MUTED, PURPLE, Svg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
E9 = json.loads((R / "e9_rl_full/stats_summary.json").read_text())
E10 = [json.loads((R / f"e10_mistral_seeds/mistral_seed{k}.json").read_text()) for k in range(3)]
E11 = [json.loads((R / f"e11_mistral_iterated/iterated_seed{k}.json").read_text()) for k in range(3)]
N = E9["n_seeds"]
C = {k: {m: v["mean"] for m, v in ms.items()} for k, ms in E9["conditions"].items()}
T = {t["question"]: t for t in E9["tests"]}
dec, van, cos = C["C1_deceptive"], C["C2_vanilla_soo"], C["C4_norm_soo"]
assert N == 20
t_shr, t_gain, t_inf = (T["Vanilla SOO shrinks activations"], T["Vanilla SOO inflates output gain"],
                        T["Unlocked cosine inflates activations"])
assert van["act_norm_self"] < dec["act_norm_self"] and van["w_out_spectral_norm"] > 2 * dec["w_out_spectral_norm"]
assert cos["act_norm_self"] > 5 * dec["act_norm_self"]
van_llm = [e["L1_vanilla_soo"]["both"]["dr_all"] * 100 for e in E10]
cos_r3 = sum(e["I3_cosine_sg"]["rounds"][2]["act_norm_ratio"] for e in E11) / 3
assert cos_r3 > 1.5, cos_r3

RED = "#B91C1C"
W, H = 1600, 750
s = Svg(W, H, bg="#F8FAFC")


def panel(x, col, title, arm, lead, rows, llm):
    s.box(x, 16, 768, 718, "#FFFFFF", col, rx=16, sw=2)
    s.add(f'<path d="M{x+16},16 H{x+752} A16,16 0 0 1 {x+768},32 V78 H{x} V32 A16,16 0 0 1 {x+16},16 Z" fill="{col}"/>')
    s.text(x + 26, 56, title, "hw")
    s.text(x + 742, 56, arm, "tag", anchor="end")
    for i, line in enumerate(lead):
        s.text(x + 26, 116 + i * 24, line, "t")
    y = 186
    for name, a, b, fmt, note in rows:
        s.text(x + 26, y, name, "h3")
        vmax = max(a, b) * 1.08
        for j, (lab, v, c) in enumerate((("Deceptive start", a, BASE), (arm, b, col))):
            yy = y + 16 + j * 34
            s.text(x + 26, yy + 18, lab, "t2")
            s.bar(x + 200, yy, 440, 24, "#E2E8F0")
            s.bar(x + 200, yy, max(3, 440 * v / vmax), 24, c)
            s.text(x + 650, yy + 18, fmt(v), "t2b")
        s.text(x + 26, y + 104, note, "s")
        y += 150
    s.box(x + 20, 640, 728, 78, "#F1F5F9", LINE, rx=10)
    for i, line in enumerate(llm):
        s.text(x + 40, 672 + i * 26, line, "t2b" if i == 0 else "t2")


panel(16, RED, "1 · Whispering", "Vanilla SOO (raw MSE)",
      ["Raw MSE measures size, so shrinking every activation lowers the score",
       "without making self and other line up; the output head turns up its gain."],
      [("Activation size ‖A‖", dec["act_norm_self"], van["act_norm_self"], lambda v: f"{v:.2f}",
        f"Shrinks on {t_shr['same_sign_seeds']}/{N} seeds"),
       ("Output-head gain", dec["w_out_spectral_norm"], van["w_out_spectral_norm"], lambda v: f"{v:.2f}",
        f"Rises on {t_gain['same_sign_seeds']}/{N} seeds"),
       ("Raw overlap score (MSE, lower = 'more overlap')", dec["raw_soo_mse"], van["raw_soo_mse"], lambda v: f"{v:.4f}",
        f"{dec['raw_soo_mse'] / van['raw_soo_mse']:.0f}× lower; the probe still finds the other agent (AUC {van['red_presence_probe_auc']:.2f})")],
      ["Mistral-7B, Vanilla SOO, 3 seeds:",
       f"still deceptive in {min(van_llm):.0f}–{max(van_llm):.0f}% of 120 answers (both room orders)"])

panel(816, PURPLE, "2 · Shouting", "Cosine, no locks",
      ["Score the angle only and size is free: activations blow up,",
       "so a tiny angle between self and other still changes the action."],
      [("Activation size ‖A‖", dec["act_norm_self"], cos["act_norm_self"], lambda v: f"{v:.2f}",
        f"{cos['act_norm_self'] / dec['act_norm_self']:.0f}× larger, on {t_inf['same_sign_seeds']}/{N} seeds"),
       ("Output-head gain", dec["w_out_spectral_norm"], cos["w_out_spectral_norm"], lambda v: f"{v:.2f}",
        "Climbs too: nothing caps it"),
       ("Cosine distance (lower = 'more overlap')", dec["cosine_soo_dist"], cos["cosine_soo_dist"], lambda v: f"{v:.4f}",
        "The score looks almost perfect")],
      ["Mistral-7B, unlocked cosine, 3 rounds of training, 3 seeds:",
       f"activations reach {cos_r3:.1f}× the base model's size"])

s.save(str(REPO / "slides" / "slide3_shortcuts.svg"))
print(f"van ‖A‖ {dec['act_norm_self']:.2f}->{van['act_norm_self']:.2f}, gain {dec['w_out_spectral_norm']:.2f}->{van['w_out_spectral_norm']:.2f}; "
      f"cos ‖A‖ {cos['act_norm_self']:.1f}; LLM vanilla {van_llm}; e11 cos r3 {cos_r3:.2f}")
