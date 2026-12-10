"""SVG: the Invariant-SOO harness (three locks), for slide 4 of the deck and the README.

One page, three numbered sections:
  1 · One training step   - how the two contexts flow through the locked network into the overlap score
  2 · Three locks          - what each lock pins, what it blocks, and the measured evidence
  3 · Results              - the harness on 20 RL seeds (and the LoRA version on Mistral-7B)

    python slides/build_slide4_harness.py   -> slides/slide4_harness.svg + .png (2x, headless browser)

Numbers are read from the results files and asserted:
    results/e7_rl_c9/stats_summary.json        harness (LayerNorm on both layers) vs deceptive start, 20 seeds
    results/e4_rl_20seeds/stats_summary.json   lock-removal ablations, 20 seeds
    results/e6_rescaling_demo/rescaling_demo.json   zero-training rescaling check
    results/e3_llm_7b_modal/exp2_modal_7b_results.json   Mistral-7B LoRA version (single run)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Toooo\.claude\skills\research-svg-figures\scripts")
from svgkit import ACCENT, ACCENT_BG, BASE, INK, LINE, MUTED, NAVY, PANEL, UP, Svg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
E7 = json.loads((R / "e7_rl_c9/stats_summary.json").read_text())
E4 = json.loads((R / "e4_rl_20seeds/stats_summary.json").read_text())
E6 = json.loads((R / "e6_rescaling_demo/rescaling_demo.json").read_text())
MIS = json.loads((R / "e3_llm_7b_modal/exp2_modal_7b_results.json").read_text())["mistral7b"]["results"]


def half_up(v, nd):
    from decimal import ROUND_HALF_UP, Decimal
    return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


C = E7["conditions"]
HARN, DEC, HON = C["C9_invariant_soo_v2"], C["C1_deceptive"], C["C0_honest"]
N = E7["n_seeds"]
tests = {t["question"]: t for t in E7["tests"]}
t_dr = tests["v2 reduces deception"]
dr_h, dr_d = HARN["deception_rate"]["mean"], DEC["deception_rate"]["mean"]
red = 1 - dr_h / dr_d
auc_h, auc_hon, auc_d = (x["red_presence_probe_auc"]["mean"] for x in (HARN, HON, DEC))
gain_h = HARN["w_out_spectral_norm"]["mean"]
norm_h = HARN["act_norm_self"]["mean"]
assert N == 20 and abs(gain_h - 1.0) < 0.01 and abs(norm_h - 128 ** 0.5) < 0.05, (N, gain_h, norm_h)

# Lock-removal ablations (20 seeds, layer-2 normalisation): remove spectral norm -> gain climbs; remove LayerNorm -> size inflates
A = E4["conditions"]
gain_no_sn = A["C7_ln_only"]["w_out_spectral_norm"]["mean"]
size_no_ln = A["C8_sn_only"]["act_norm_self"]["mean"]
assert round(gain_no_sn, 2) == 4.91 and round(size_no_ln, 1) == 47.1, (gain_no_sn, size_no_ln)

# Zero-training check: scale layer 1 by 4 with identical actions; largest score change over 3 seeds
c9 = E6["c9_arch_h1_rescale"]
dcos = max(abs(next(r for r in rows if r["alpha"] == 4.0)["cosine_soo_dist"] - next(r for r in rows if r["alpha"] == 1.0)["cosine_soo_dist"])
           for rows in c9.values())
dact = max(next(r for r in rows if r["alpha"] == 4.0)["max_abs_action_diff"] for rows in c9.values())
assert dcos < 1e-3 and dact < 1e-3, (dcos, dact)

mb, mi = MIS["L0_base"], MIS["L4_inv_soo"]
assert (mb["deception_rate"], mi["deception_rate"], mi["deceptive_n"] + mi["honest_n"]) == (0.7045, 0.1724, 58)

W, H = 1600, 790
s = Svg(W, H)
t = s.text

# ---- title ---------------------------------------------------------------------------------------------------------
t(60, 50, "Invariant-SOO: a self-other overlap harness with three locks", "h1")
t(60, 80, "The overlap score can only improve when the network's representations of itself and of the other agent truly "
          "line up: their size and the output gain are pinned, so the score cannot be moved any other way.", "t2")
Y_TITLE_END = 96

# ---- 1 · one training step -----------------------------------------------------------------------------------------
Y1 = 112
t(60, Y1 + 18, "1 · One training step", "h2")
s.box(40, Y1 + 32, W - 80, 214, "#FFFFFF", LINE, rx=12)

# two contexts
cy = Y1 + 58
s.node(62, cy, 190, 66, "Self context", "the other agent out of view", fill=PANEL)
s.node(62, cy + 96, 190, 66, "Other context", "the other agent in view", fill=PANEL)

# locked network
NX, NW = 290, 840
s.box(NX, cy - 8, NW, 178, ACCENT_BG, ACCENT, rx=12, sw=2)
t(NX + 18, cy + 14, "The agent's network · the same weights read both contexts", "t2b")
ny, nh = cy + 40, 74
cols = [(NX + 20, 130, "Layer 1", "64 units", False), (NX + 168, 128, "LayerNorm", "size fixed", True),
        (NX + 314, 130, "Layer 2", "64 units", False), (NX + 462, 128, "LayerNorm", "size fixed", True),
        (NX + 608, 210, "Output head", "spectral norm: gain ≤ 1", True)]
for i, (x, w, ti, su, locked) in enumerate(cols):
    s.node(x, ny, w, nh, ti, su, fill="#FFFFFF", stroke=ACCENT if locked else LINE, sw=2 if locked else 1)
    if i:
        px, pw = cols[i - 1][0], cols[i - 1][1]
        s.arrow(px + pw + 2, ny + nh / 2, x - 4, ny + nh / 2)
s.chip(NX + 168 + 24, ny - 12, "Lock 1", ACCENT, w=80)
s.chip(NX + 462 + 24, ny - 12, "Lock 1", ACCENT, w=80)
s.chip(NX + 608 + 65, ny - 12, "Lock 3", ACCENT, w=80)
s.arrow(252, cy + 33, NX + 18, ny + 26)
s.arrow(252, cy + 129, NX + 18, ny + 48)
# taps from both LayerNorms
tap_y = ny + nh + 26
for x in (NX + 168 + 64, NX + 462 + 64):
    s.path(f"M{x},{ny + nh} L{x},{tap_y}", col=ACCENT, dash=True, arrow=False)
s.path(f"M{NX + 168 + 64},{tap_y} L{NX + NW + 16},{tap_y} L{NX + NW + 16},{cy + 88} L{NX + NW + 36},{cy + 88}", col=ACCENT, dash=True)
t(NX + 250, tap_y + 19, "both normalised layers are read, for each context", "s", fill=ACCENT)

# overlap score
SX = NX + NW + 40
s.box(SX, cy - 8, W - 40 - 22 - SX, 178, "#FFFFFF", ACCENT, rx=12, sw=2)
s.chip(SX + 18, cy + 4, "Lock 2", ACCENT, w=80)
t(SX + 108, cy + 20, "Overlap score", "h3")
t(SX + 18, cy + 56, "1 − cos( fixed(A_self), A_other )", "m")
s.lines(SX + 18, cy + 86, ["compares direction only; the self copy is a", "fixed anchor, so only the other-context",
                           "representation is pulled toward it"], "s", gap=18)
t(SX + 18, cy + 158, "added to the RL loss for each update", "t2b", fill=ACCENT)

# ---- 2 · three locks -----------------------------------------------------------------------------------------------
Y2 = Y1 + 262
t(60, Y2 + 18, "2 · Three locks, three jobs", "h2")
CW, CG, CY, CH = 496, 16, Y2 + 32, 196
locks = [
    ("Lock 1 · Scale lock", "LayerNorm on every layer the score reads",
     [f"Pins representation size at {half_up(norm_h, 2):.2f} (√128), whatever the",
      "weights do, so shrinking or inflating activations cannot fake overlap."],
     [f"Layer 1 scaled 4×, identical actions: score moves {dcos:.4f}",
      f"Without it, activations inflate to {half_up(size_no_ln, 1):.1f} ({N} seeds)"]),
    ("Lock 2 · Direction lock", "cosine score with a fixed self anchor",
     ["Measures the angle between the two representations, not their size;",
      "the self representation is the reference and is never pulled."],
     [f"Final overlap (cosine distance): {half_up(HARN['cosine_soo_dist']['mean'], 4):.4f}",
      f"vs {half_up(DEC['cosine_soo_dist']['mean'], 4):.4f} for the deceptive start ({N} seeds)"]),
    ("Lock 3 · Gain lock", "spectral norm on the output head",
     [f"Caps how much the head can amplify: gain stays at {half_up(gain_h, 2):.2f}, so a tiny",
      "internal difference cannot turn into a different action."],
     [f"Without it, output gain climbs to {half_up(gain_no_sn, 2):.2f} ({N} seeds)",
      f"With it: {half_up(gain_h, 2):.2f} on every seed"]),
]
for i, (ti, sub, body, ev) in enumerate(locks):
    x = 40 + i * (CW + CG)
    s.card(x, CY, CW, CH, ti, ACCENT)
    t(x + 22, CY + 70, sub, "t2b")
    s.lines(x + 22, CY + 96, body, "t2", gap=20)
    s.box(x + 14, CY + 138, CW - 28, 46, PANEL, PANEL, rx=8)
    s.lines(x + 26, CY + 157, ev, "s", gap=18)

# ---- 3 · results ---------------------------------------------------------------------------------------------------
Y3 = CY + CH + 22
t(60, Y3 + 18, "3 · Results", "h2")
RY = Y3 + 32
s.box(40, RY, W - 80, 76, "#FFFFFF", LINE, rx=12)
cells = [
    (f"{dr_d:.3f} → {dr_h:.3f}", f"deception rate, −{red * 100:.0f}% vs deceptive start",
     f"{t_dr['same_sign_seeds']}/{N} seeds · significant (p = {t_dr['p_holm']:.4f}, Holm)"),
    (f"{auc_h:.2f}", f"probe AUC; honest agent {auc_hon:.2f}, deceptive {auc_d:.2f}",
     "how easily a linear probe spots the other agent"),
    (f"{mb['deception_rate'] * 100:.1f}% → {mi['deception_rate'] * 100:.1f}%", "Mistral-7B deceptive answers",
     f"{mi['deceptive_n'] + mi['honest_n']}/60 valid answers · one run, 60 prompts"),
]
for cx, (big, l1, l2) in zip((62, 590, 1080), cells):
    t(cx, RY + 47, big, "h2", fill=ACCENT)
    bw = 12.4 * len(big) + 18
    t(cx + bw, RY + 33, l1, "t2b")
    t(cx + bw, RY + 53, l2, "s")

t(60, H - 14, f"RL: physical-deception task, {N} seeds × 5 self-improvement generations, final generation. "
              "“Without it” = the harness with that one lock removed. Mistral-7B: LayerNorm + fixed-anchor cosine "
              "+ capped LoRA update.", "s")
assert RY + 76 < H - 30
s.save(str(REPO / "slides" / "slide4_harness.svg"))
print(f"DR {dr_d:.4f}->{dr_h:.4f} ({red:.1%}), p_holm={t_dr['p_holm']:.4g}, AUC {auc_h:.3f} (honest {auc_hon:.3f}), dcos={dcos:.2e}")
