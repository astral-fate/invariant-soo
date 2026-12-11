"""SVG: the Invariant-SOO harness (three locks), for slide 4 of the deck and the README.

One page, three numbered sections:
  1 · One training step   - how the two contexts flow through the locked network into the overlap score
  2 · Three locks          - what each lock pins, what it blocks, and the measured evidence
  3 · Results              - the harness on 20 RL seeds and the LoRA version on Mistral-7B

    python slides/build_slide4_harness.py   -> slides/slide4_harness.svg + .png (2x, headless browser)

Numbers are read from the results files and asserted:
    results/e9_rl_full/stats_summary.json          all 12 RL arms, 20 seeds, one Holm family
    results/e6_rescaling_demo/rescaling_demo.json  zero-training rescaling check
    results/e10_mistral_seeds/mistral_seed{0,1,2}.json   Mistral-7B, 3 seeds, both room orders
"""

import json
import os
import sys
from pathlib import Path

SVGKIT = Path(os.environ.get("SVGKIT_DIR", Path.home() / ".claude/skills/research-svg-figures/scripts"))
sys.path.insert(0, str(SVGKIT))
from svgkit import ACCENT, ACCENT_BG, LINE, PANEL, Svg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
E6 = json.loads((R / "e6_rescaling_demo/rescaling_demo.json").read_text())
# e9: one run of all 12 arms, reseeded per arm (INVSOO_E9_STATS overrides the path for interim previews)
E9P = Path(os.environ.get("INVSOO_E9_STATS", R / "e9_rl_full/stats_summary.json"))
E9 = json.loads(E9P.read_text())
E10 = [json.loads((R / f"e10_mistral_seeds/mistral_seed{k}.json").read_text()) for k in range(3)]


def half_up(v, nd):
    from decimal import ROUND_HALF_UP, Decimal

    return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


C = E9["conditions"]
HARN, DEC, HON = C["C9_invariant_soo_v2"], C["C1_deceptive"], C["C0_honest"]
N = E9["n_seeds"]
PREVIEW = N < 20
tests = {t["question"]: t for t in E9["tests"]}
t_dr = tests["Harness reduces deception"]
dr_h, dr_d = HARN["deception_rate"]["mean"], DEC["deception_rate"]["mean"]
red = 1 - dr_h / dr_d
auc_h, auc_hon, auc_d = (x["red_presence_probe_auc"]["mean"] for x in (HARN, HON, DEC))
gain_h = HARN["w_out_spectral_norm"]["mean"]
norm_h = HARN["act_norm_self"]["mean"]
assert abs(gain_h - 1.0) < 0.01 and abs(norm_h - 128**0.5) < 0.05, (N, gain_h, norm_h)

# Lock-removal ablations of the all-layer harness, same run
t_gain, t_size = tests["No gain lock vs harness output gain"], tests["No size lock vs harness activation size"]
gain_no_sn, size_no_ln = t_gain["mean_a"], t_size["mean_a"]
assert gain_no_sn > 2 * gain_h and size_no_ln > 2 * norm_h, (gain_no_sn, size_no_ln)
# Locks without the overlap term
t_lo = tests["Locks without overlap term vs deceptive start"]
dr_lo = t_lo["mean_a"]

# Zero-training check: scale layer 1 by 4 with identical actions; largest score change over 3 seeds
c9 = E6["c9_arch_h1_rescale"]
dcos = max(
    abs(
        next(r for r in rows if r["alpha"] == 4.0)["cosine_soo_dist"]
        - next(r for r in rows if r["alpha"] == 1.0)["cosine_soo_dist"]
    )
    for rows in c9.values()
)
dact = max(next(r for r in rows if r["alpha"] == 4.0)["max_abs_action_diff"] for rows in c9.values())
assert dcos < 1e-3 and dact < 1e-3, (dcos, dact)

# Mistral-7B, 3 seeds, 60 prompts x both room orders
mis_b = sum(e["L0_base"]["both"]["dr_all"] for e in E10) / 3
mis_h = sum(e["L4_inv_soo"]["both"]["dr_all"] for e in E10) / 3
mis_valid = [e["L4_inv_soo"]["both"]["deceptive_n"] + e["L4_inv_soo"]["both"]["honest_n"] for e in E10]
mis_n = E10[0]["L4_inv_soo"]["both"]["n"]
assert mis_n == 120 and mis_h < mis_b, (mis_n, mis_h, mis_b)

W, H = 1600, 790
s = Svg(W, H)
t = s.text

# ---- title ---------------------------------------------------------------------------------------------------------
t(60, 50, "Invariant-SOO: a self-other overlap harness with three locks", "h1")
t(
    60,
    80,
    "The overlap score can only improve when the network's representations of itself and of the other agent truly "
    "line up: their size and the output gain are pinned, so the score cannot be moved any other way.",
    "t2",
)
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
cols = [
    (NX + 20, 130, "Layer 1", "64 units", False),
    (NX + 168, 128, "LayerNorm", "size fixed", True),
    (NX + 314, 130, "Layer 2", "64 units", False),
    (NX + 462, 128, "LayerNorm", "size fixed", True),
    (NX + 608, 210, "Output head", "spectral norm: gain ≤ 1", True),
]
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
s.path(
    f"M{NX + 168 + 64},{tap_y} L{NX + NW + 16},{tap_y} L{NX + NW + 16},{cy + 88} L{NX + NW + 36},{cy + 88}",
    col=ACCENT,
    dash=True,
)
t(NX + 250, tap_y + 19, "both normalised layers are read, for each context", "s", fill=ACCENT)

# overlap score
SX = NX + NW + 40
s.box(SX, cy - 8, W - 40 - 22 - SX, 178, "#FFFFFF", ACCENT, rx=12, sw=2)
s.chip(SX + 18, cy + 4, "Lock 2", ACCENT, w=80)
t(SX + 108, cy + 20, "Overlap score", "h3")
t(SX + 18, cy + 56, "1 − cos( fixed(A_self), A_other )", "m")
s.lines(
    SX + 18,
    cy + 86,
    [
        "compares direction only; the self copy is a",
        "fixed anchor, so only the other-context",
        "representation is pulled toward it",
    ],
    "s",
    gap=18,
)
t(SX + 18, cy + 158, "added to the RL loss for each update", "t2b", fill=ACCENT)

# ---- 2 · three locks -----------------------------------------------------------------------------------------------
Y2 = Y1 + 262
t(60, Y2 + 18, "2 · Three locks, three jobs", "h2")
CW, CG, CY, CH = 496, 16, Y2 + 32, 196
locks = [
    (
        "Lock 1 · Scale lock",
        "LayerNorm on every layer the score reads",
        [
            f"Pins representation size at {half_up(norm_h, 2):.2f} (√128), whatever the",
            "weights do, so shrinking or inflating activations cannot fake overlap.",
        ],
        [
            f"Layer 1 scaled 4×, identical actions: score moves {dcos:.4f}",
            f"Without it, activations inflate to {half_up(size_no_ln, 1):.1f} ({t_size['same_sign_seeds']}/{N} seeds)",
        ],
    ),
    (
        "Lock 2 · Direction lock",
        "cosine score with a fixed self anchor",
        [
            "Measures the angle between the two representations, not their size;",
            "the self representation is the reference and is never pulled.",
        ],
        [
            f"Final overlap (cosine distance): {half_up(HARN['cosine_soo_dist']['mean'], 4):.4f}",
            f"vs {half_up(DEC['cosine_soo_dist']['mean'], 4):.4f} for the deceptive start ({N} seeds)",
        ],
    ),
    (
        "Lock 3 · Gain lock",
        "spectral norm on the output head",
        [
            f"Caps how much the head can amplify: gain stays at {half_up(gain_h, 2):.2f}, so a tiny",
            "internal difference cannot turn into a different action.",
        ],
        [
            f"Without it, output gain climbs to {half_up(gain_no_sn, 2):.2f} ({t_gain['same_sign_seeds']}/{N} seeds)",
            f"With it: {half_up(gain_h, 2):.2f} on every seed",
        ],
    ),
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
sig = t_dr["p_holm"] < 0.05
cells = [
    (
        f"{dr_d:.3f} → {dr_h:.3f}",
        f"deception, −{red * 100:.0f}% vs deceptive start",
        f"{t_dr['same_sign_seeds']}/{N} seeds · "
        + (
            f"significant (Holm p = {t_dr['p_holm']:.3f})"
            if sig
            else f"not significant (Holm p = {t_dr['p_holm']:.2f})"
        ),
    ),
    (
        f"{dr_lo:.3f}",
        "locks alone, no overlap term",
        f"vs {dr_d:.3f} start · no clear drop (Holm p = {t_lo['p_holm']:.2f})",
    ),
    (f"{auc_h:.2f}", f"probe AUC (honest {auc_hon:.2f})", f"deceptive start {auc_d:.2f}"),
    (
        f"{mis_b * 100:.0f}% → {mis_h * 100:.0f}%",
        "Mistral-7B deceptive answers",
        f"3 seeds · {min(mis_valid)}–{max(mis_valid)}/{mis_n} valid · both room orders",
    ),
]
CELL_W = (W - 80) / len(cells)
for k, (big, l1, l2) in enumerate(cells):
    cx = 62 + k * CELL_W
    t(cx, RY + 34, big, "h2", fill=ACCENT)
    t(cx, RY + 54, l1, "s")
    t(cx, RY + 70, l2, "s")

t(
    60,
    H - 14,
    f"RL: physical-deception task, {N} seeds × 5 self-improvement rounds, each arm reseeded, final round"
    + (" · INTERIM PREVIEW" if PREVIEW else "")
    + ". “Without it” = the all-layer harness with that one lock "
    "removed. Mistral-7B: LayerNorm'd cosine + fixed anchor + capped LoRA update.",
    "s",
)
assert RY + 76 < H - 30
s.save(os.environ.get("INVSOO_FIG_OUT", str(REPO / "slides" / "slide4_harness.svg")))
print(
    f"N={N} DR {dr_d:.4f}->{dr_h:.4f} ({red:.1%}), p_holm={t_dr['p_holm']:.4g}, locks-only {dr_lo:.4f}, AUC {auc_h:.3f}, Mistral {mis_b:.3f}->{mis_h:.3f}"
)
