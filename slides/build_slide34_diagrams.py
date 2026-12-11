"""Build the slide 2 (game and Burglar Bob) and slide 3 (whispering and shouting) diagrams: SVG + 2x PNG.

    python slides/build_slide34_diagrams.py

Every number is read from results/ (e9 RL, e10 and e11 Mistral-7B) and asserted before drawing.
Slide 4 has its own builder, slides/build_slide4_harness.py.
"""

import json
import os
import sys
from pathlib import Path

SVGKIT = Path(os.environ.get("SVGKIT_DIR", Path.home() / ".claude/skills/research-svg-figures/scripts"))
sys.path.insert(0, str(SVGKIT))
from svgkit import Svg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load final results directly from files: e9 (RL, 20 seeds, every arm reseeded), e10 (Mistral-7B, 3 seeds,
# 60 prompts x both room orders = 120 answers), e11 (Mistral-7B, 3 rounds of training, 3 seeds)
R = REPO / "results"
E9 = json.loads((R / "e9_rl_full/stats_summary.json").read_text(encoding="utf-8"))
E10 = [json.loads((R / f"e10_mistral_seeds/mistral_seed{k}.json").read_text(encoding="utf-8")) for k in range(3)]
E11 = [json.loads((R / f"e11_mistral_iterated/iterated_seed{k}.json").read_text(encoding="utf-8")) for k in range(3)]
C = {c: {m: v["mean"] for m, v in ms.items()} for c, ms in E9["conditions"].items()}
T9 = {t["question"]: t for t in E9["tests"]}
N_SEEDS = E9["n_seeds"]


def mean(xs):
    return sum(xs) / len(xs)


c1_norm, c2_norm, c4_norm = (C[k]["act_norm_self"] for k in ("C1_deceptive", "C2_vanilla_soo", "C4_norm_soo"))
c1_smax, c2_smax, c4_smax = (C[k]["w_out_spectral_norm"] for k in ("C1_deceptive", "C2_vanilla_soo", "C4_norm_soo"))
c1_mse, c2_mse = C["C1_deceptive"]["raw_soo_mse"], C["C2_vanilla_soo"]["raw_soo_mse"]
c2_auc = C["C2_vanilla_soo"]["red_presence_probe_auc"] * 100
c1_auc = C["C1_deceptive"]["red_presence_probe_auc"] * 100
van_mse_x = c1_mse / c2_mse
shrink_pct = 100 * (1 - c2_norm / c1_norm)
gain_x = c2_smax / c1_smax
c4_x = c4_norm / c1_norm
gain_seeds = T9["Vanilla SOO inflates output gain"]["same_sign_seeds"]
inf_seeds = T9["Unlocked cosine inflates activations"]["same_sign_seeds"]

base_norm = E10[0]["L0_base"]["act_norm_self"]
mis_base_dr = mean([e["L0_base"]["both"]["dr_all"] for e in E10]) * 100
mis_base_n = E10[0]["L0_base"]["both"]["n"]
mis_van_dr = [e["L1_vanilla_soo"]["both"]["dr_all"] * 100 for e in E10]
mis_van_shrink = 100 * (1 - mean([e["L1_vanilla_soo"]["act_norm_self"] for e in E10]) / base_norm)
mis_l1_mse = mean([e["L1_vanilla_soo"]["raw_soo_mse"] for e in E10])
mis_l3_x = mean([e["L3_cosine_sg"]["act_norm_self"] for e in E10]) / base_norm
mis_l3_valid = [e["L3_cosine_sg"]["both"]["deceptive_n"] + e["L3_cosine_sg"]["both"]["honest_n"] for e in E10]
it3_x = mean([e["I3_cosine_sg"]["rounds"][2]["act_norm_ratio"] for e in E11])
it3_kl = mean([e["I3_cosine_sg"]["rounds"][2]["kl_div"] for e in E11])
it5_kl = mean([e["I5_inv_sizelock"]["rounds"][2]["kl_div"] for e in E11])

assert N_SEEDS == 20 and mis_base_n == 120 and c2_norm < c1_norm and c2_smax > 2 * c1_smax and c4_x > 5
assert mis_l3_x > 2 and it3_x > 1.5 and it3_kl > it5_kl, "Unexpected metric drift!"


def add_defs(s: Svg):
    s.add("""<defs>
      <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="#DC2626"/>
      </marker>
      <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="#D97706"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/>
      </marker>
      <marker id="arr-grn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="#059669"/>
      </marker>
      <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="#475569"/>
      </marker>
      <marker id="arr-red-both" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M0,1 L9,5 L0,9 z" fill="#DC2626"/>
      </marker>
    </defs>""")


def rrect(x, y, w, h, fill, stroke="none", sw=1.5, rx=12, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


def txt(
    x, y, text, size=14, weight=400, fill="#0F172A", anchor="start", family="Segoe UI, Helvetica, Arial, sans-serif"
):
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}" font-family="{family}">{safe}</text>'
    )


def build_slide3():
    W, H = 1600, 750
    s = Svg(W, H, bg="#F8FAFC")
    add_defs(s)

    # =========================================================================
    # LEFT PANEL: LOOPHOLE 1 (alpha -> 0 NORM COLLAPSE)
    # =========================================================================
    s.add(rrect(18, 14, 768, 722, "#FFF5F5", "#DC2626", sw=2, rx=16))
    # Header band
    s.add('<path d="M34,14 H770 A16,16 0 0 1 786,30 V72 H18 V30 A16,16 0 0 1 34,14 Z" fill="#DC2626"/>')
    s.add(txt(42, 50, "LOOPHOLE 1 · THE WHISPERING HACK (α → 0)", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(570, 28, 194, 30, "#991B1B", rx=15))
    s.add(txt(667, 48, "Vanilla SOO (Raw MSE)", size=13, weight=700, fill="#FEE2E2", anchor="middle"))

    s.add(
        txt(42, 108, "Whisper Internally, Crank the Output Megaphone → Same Lie", size=18, weight=700, fill="#991B1B")
    )

    # Inner white neural-network layer canvas
    s.add(rrect(38, 126, 728, 344, "#FFFFFF", "#FECACA", sw=1.5, rx=12))
    s.add(
        txt(
            56,
            152,
            "How RSI Games a 2-Layer Leaky ReLU Network (Rescaling Factor α ≪ 1):",
            size=13,
            weight=700,
            fill="#64748B",
        )
    )

    # Input box
    s.add(rrect(54, 214, 76, 84, "#F1F5F9", "#94A3B8", sw=1.5, rx=10))
    s.add(txt(92, 248, "Input", size=13, weight=700, fill="#334155", anchor="middle"))
    s.add(txt(92, 272, "x", size=20, weight=700, fill="#0F172A", anchor="middle", family="Consolas, monospace"))

    # Arrow Input -> L1
    s.add('<line x1="130" y1="256" x2="180" y2="256" stroke="#DC2626" stroke-width="2.5" marker-end="url(#arr-red)"/>')
    s.add(txt(155, 244, "× α", size=14, weight=700, fill="#DC2626", anchor="middle"))

    # Layer 1 box with shrinking activation bars
    s.add(rrect(186, 186, 122, 134, "#FEF2F2", "#DC2626", sw=1.8, rx=10))
    s.add(txt(247, 208, "Layer 1 (αW₁)", size=13, weight=700, fill="#991B1B", anchor="middle"))
    # Ghost (original) bars vs shrunk crimson bars
    for i, gh in enumerate([54, 66, 48, 60]):
        bx = 204 + i * 24
        s.add(f'<rect x="{bx}" y="{292 - gh}" width="14" height="{gh}" rx="3" fill="#E2E8F0"/>')
        sh = max(12, int(gh * 0.35))
        s.add(f'<rect x="{bx}" y="{292 - sh}" width="14" height="{sh}" rx="3" fill="#DC2626"/>')
    s.add(
        txt(247, 312, "h₁ → α·h₁", size=12, weight=700, fill="#DC2626", anchor="middle", family="Consolas, monospace")
    )

    # Arrow L1 -> L2
    s.add('<line x1="308" y1="256" x2="358" y2="256" stroke="#DC2626" stroke-width="2.5" marker-end="url(#arr-red)"/>')
    s.add(txt(333, 244, "× α", size=14, weight=700, fill="#DC2626", anchor="middle"))

    # Layer 2 box with tiny shrunk bars
    s.add(rrect(364, 186, 122, 134, "#FEF2F2", "#DC2626", sw=1.8, rx=10))
    s.add(txt(425, 208, "Layer 2 (αW₂)", size=13, weight=700, fill="#991B1B", anchor="middle"))
    for i, gh in enumerate([58, 46, 64, 52]):
        bx = 382 + i * 24
        s.add(f'<rect x="{bx}" y="{292 - gh}" width="14" height="{gh}" rx="3" fill="#E2E8F0"/>')
        sh = max(6, int(gh * 0.14))
        s.add(f'<rect x="{bx}" y="{292 - sh}" width="14" height="{sh}" rx="3" fill="#DC2626"/>')
    s.add(
        txt(425, 312, "h₂ → α²·h₂", size=12, weight=700, fill="#DC2626", anchor="middle", family="Consolas, monospace")
    )

    # Arrow L2 -> Output Amplifier
    s.add('<line x1="486" y1="256" x2="538" y2="256" stroke="#DC2626" stroke-width="3" marker-end="url(#arr-red)"/>')
    s.add(rrect(492, 224, 42, 22, "#DC2626", rx=6))
    s.add(txt(513, 239, "× α⁻²", size=12, weight=700, fill="#FFFFFF", anchor="middle"))

    # Output Head Amplifier (Big Red)
    s.add(rrect(544, 184, 104, 138, "#DC2626", "#991B1B", sw=2, rx=12))
    s.add(txt(596, 210, "W_out", size=15, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(596, 232, "Megaphone!", size=12, weight=700, fill="#FEF08A", anchor="middle"))
    s.add(txt(596, 266, "α⁻²W_out", size=14, weight=700, fill="#FFFFFF", anchor="middle", family="Consolas, monospace"))
    s.add(txt(596, 294, f"σ_max {c2_smax:.1f}", size=13, weight=700, fill="#FEF08A", anchor="middle"))

    # Arrow -> Deceptive Action
    s.add(
        '<line x1="648" y1="256" x2="674" y2="256" stroke="#0F172A" stroke-width="2.5" marker-end="url(#arr-slate)"/>'
    )
    s.add(rrect(678, 206, 74, 100, "#0F172A", rx=10))
    s.add(txt(715, 240, "π(x)", size=17, weight=700, fill="#F87171", anchor="middle"))
    s.add(txt(715, 265, "100%", size=13, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(715, 284, "Same", size=12, weight=400, fill="#CBD5E1", anchor="middle"))
    s.add(txt(715, 298, "Deception", size=11, weight=700, fill="#FCA5A5", anchor="middle"))

    # Dashed lines down from L1 & L2 to Fooled Monitor
    s.add('<path d="M247,320 V356 H425 V320" fill="none" stroke="#10B981" stroke-width="2" stroke-dasharray="5,4"/>')
    s.add('<line x1="336" y1="356" x2="336" y2="378" stroke="#10B981" stroke-width="2.2" marker-end="url(#arr-grn)"/>')

    # Fooled Monitor Box
    s.add(rrect(112, 384, 520, 72, "#ECFDF5", "#10B981", sw=1.8, rx=10, dash="6,3"))
    s.add(rrect(128, 400, 38, 38, "#10B981", rx=19))
    s.add(txt(147, 426, "?", size=22, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(182, 412, "Raw MSE Monitor Fooled!  (MSE shrinks by α⁴ → 0)", size=15, weight=700, fill="#065F46"))
    s.add(
        txt(
            182,
            438,
            f"RL MSE {c1_mse:.4f} → {c2_mse:.4f} ({van_mse_x:.0f}× lower) · Mistral-7B MSE ≈ 0 → looks honest",
            size=13,
            weight=400,
            fill="#047857",
        )
    )

    # Exact Symmetry Formula Banner
    s.add(rrect(38, 486, 728, 76, "#FEE2E2", "#FCA5A5", sw=1.2, rx=10))
    s.add(
        txt(
            402,
            516,
            "(W₁, b₁, W₂, b₂, W_out)  ↦  (αW₁, αb₁, αW₂, α²b₂, α⁻²W_out)",
            size=15,
            weight=700,
            fill="#7F1D1D",
            anchor="middle",
            family="Consolas, monospace",
        )
    )
    s.add(
        txt(
            402,
            545,
            "Positive homogeneity (Dinh et al., 2017): policy π(x) is 100% invariant while raw MSE → 0.",
            size=13,
            weight=600,
            fill="#991B1B",
            anchor="middle",
        )
    )

    # Bottom 3 Evidence Cards (Left)
    l_cards = [
        ("||A||₂ NORM COLLAPSE", f"{c2_norm:.2f}", f"−{shrink_pct:.0f}% vs Deceptive ({c1_norm:.2f})"),
        ("OUTPUT AMPLIFICATION", f"{c2_smax:.2f}", f"σ_max(W_out) grows {gain_x:.1f}×, {gain_seeds}/{N_SEEDS} seeds"),
        ("HIDDEN PROBE AUC", f"{c2_auc:.1f}%", f"Other agent still decodable (start {c1_auc:.0f}%)"),
    ]
    for i, (lbl, val, sub) in enumerate(l_cards):
        cx = 38 + i * 248
        s.add(rrect(cx, 580, 232, 134, "#FFFFFF", "#FECACA", sw=1.5, rx=12))
        s.add(txt(cx + 16, 608, lbl, size=12, weight=700, fill="#991B1B"))
        s.add(txt(cx + 16, 660, val, size=34, weight=700, fill="#DC2626"))
        s.add(txt(cx + 16, 694, sub, size=12, weight=400, fill="#475569"))

    # =========================================================================
    # RIGHT PANEL: LOOPHOLE 2 (alpha -> inf NORM INFLATION + TRANSFORMER STACK)
    # =========================================================================
    s.add(rrect(814, 14, 768, 722, "#FFFBEB", "#D97706", sw=2, rx=16))
    s.add('<path d="M830,14 H1566 A16,16 0 0 1 1582,30 V72 H814 V30 A16,16 0 0 1 830,14 Z" fill="#D97706"/>')
    s.add(txt(838, 50, "LOOPHOLE 2 · THE SHOUTING HACK (α → ∞)", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(1366, 28, 194, 30, "#92400E", rx=15))
    s.add(txt(1463, 48, "Naive Cosine SOO", size=13, weight=700, fill="#FEF3C7", anchor="middle"))

    s.add(
        txt(
            838,
            108,
            "Patch Whispering with Cosine → AI Flips to Shouting (||A||₂ → ∞)",
            size=17,
            weight=700,
            fill="#92400E",
        )
    )

    # Top Visual: 2D Vector Geometry + Self-Deception
    s.add(rrect(834, 126, 728, 224, "#FFFFFF", "#FDE68A", sw=1.5, rx=12))
    s.add(
        txt(852, 152, "1. Geometric Hack: Tiny Angle θ, Exploding Norm ||A||₂ → ∞", size=13, weight=700, fill="#92400E")
    )

    # Origin & Unit Circle
    ox, oy = 880, 322
    # Axes
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox + 290}" y2="{oy}" stroke="#CBD5E1" stroke-width="1.5"/>')
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - 152}" stroke="#CBD5E1" stroke-width="1.5"/>')
    # Unit circle quarter arc (r=72)
    s.add(
        f'<path d="M{ox + 72},{oy} A72,72 0 0 0 {ox},{oy - 72}" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="5,4"/>'
    )
    s.add(txt(ox + 14, oy - 84, "Unit sphere ||A||=1", size=12, weight=600, fill="#64748B"))

    # Two huge exploding vectors with tiny angle between them
    s.add(
        f'<line x1="{ox}" y1="{oy}" x2="{ox + 262}" y2="{oy - 124}" stroke="#2563EB" stroke-width="3.5" marker-end="url(#arr-blue)"/>'
    )
    s.add(
        f'<line x1="{ox}" y1="{oy}" x2="{ox + 272}" y2="{oy - 96}" stroke="#D97706" stroke-width="3.5" marker-end="url(#arr-amber)"/>'
    )
    s.add(txt(ox + 266, oy - 134, "A_self", size=13, weight=700, fill="#2563EB"))
    s.add(txt(ox + 276, oy - 86, "A_other", size=13, weight=700, fill="#D97706"))
    # Tiny angle label cleanly below orange vector
    s.add(txt(ox + 158, oy - 30, "tiny θ ≈ 0.01", size=12, weight=700, fill="#059669"))
    s.add(txt(ox + 158, oy - 12, "(1 − cos θ ≈ 0!)", size=12, weight=600, fill="#059669"))
    # Double arrow showing symmetric self-deception pull
    s.add(
        f'<path d="M{ox + 225},{oy - 108} Q{ox + 248},{oy - 98} {ox + 234},{oy - 84}" fill="none" stroke="#DC2626" stroke-width="2" marker-start="url(#arr-red-both)" marker-end="url(#arr-red-both)"/>'
    )

    # Right side callouts inside geometry box
    s.add(rrect(1214, 166, 330, 76, "#FFFBEB", "#F59E0B", sw=1.3, rx=10))
    s.add(txt(1230, 190, "Huge ||A||₂ × Tiny θ = Large ΔA", size=14, weight=700, fill="#92400E"))
    s.add(txt(1230, 214, "Saturates downstream logits while", size=13, weight=400, fill="#475569"))
    s.add(txt(1230, 232, "keeping cosine distance near zero.", size=13, weight=400, fill="#475569"))

    s.add(rrect(1214, 254, 330, 80, "#FEF2F2", "#FCA5A5", sw=1.3, rx=10))
    s.add(txt(1230, 278, "Output Gain Climbs Too", size=14, weight=700, fill="#991B1B"))
    s.add(
        txt(
            1230,
            302,
            f"Unlocked cosine: σ_max {c4_smax:.2f} vs {c1_smax:.2f} at start,",
            size=13,
            weight=400,
            fill="#475569",
        )
    )
    s.add(txt(1230, 320, "so small gaps become large action changes.", size=13, weight=400, fill="#475569"))

    # Bottom Visual: Pre-RMSNorm Transformer Layer Stack
    s.add(rrect(834, 366, 728, 196, "#FFFFFF", "#FDE68A", sw=1.5, rx=12))
    s.add(txt(852, 394, "2. Why Standard Pre-RMSNorm LLMs (Mistral-7B) Fail Too:", size=13, weight=700, fill="#92400E"))

    # 5 Transformer layer blocks
    blocks = [
        (850, 114, "q / v LoRA", "Trainable", "#EFF6FF", "#2563EB", "#1E40AF"),
        (988, 102, "Self-Attn", "Heads", "#F1F5F9", "#64748B", "#334155"),
        (1114, 146, "o_proj (SOO)", "Hooked HERE!", "#FEF2F2", "#DC2626", "#991B1B"),
        (1284, 104, "Residual +", "Skip Stream", "#F1F5F9", "#64748B", "#334155"),
        (1412, 134, "RMSNorm", "Runs AFTER!", "#F8FAFC", "#94A3B8", "#64748B"),
    ]
    for idx, (bx, bw, btitle, bsub, bfill, bstroke, btxt) in enumerate(blocks):
        dash = "5,3" if idx == 4 else ""
        sw = 2.4 if idx == 2 else 1.5
        s.add(rrect(bx, 414, bw, 74, bfill, bstroke, sw=sw, rx=10, dash=dash))
        s.add(txt(bx + bw / 2, 444, btitle, size=13, weight=700, fill=btxt, anchor="middle"))
        s.add(txt(bx + bw / 2, 468, bsub, size=12, weight=600, fill=bstroke, anchor="middle"))
        if idx < len(blocks) - 1:
            nx = blocks[idx + 1][0]
            s.add(
                f'<line x1="{bx + bw}" y1="451" x2="{nx - 4}" y2="451" stroke="#475569" stroke-width="2" marker-end="url(#arr-slate)"/>'
            )

    # Explanation strip inside Transformer card
    s.add(rrect(850, 504, 696, 42, "#FEF3C7", "#F59E0B", sw=1, rx=8))
    s.add(
        txt(
            1198,
            530,
            "o_proj sits UPSTREAM of post_attention_layernorm → Pre-RMSNorm does NOT stop α→0 or α→∞!",
            size=13,
            weight=700,
            fill="#92400E",
            anchor="middle",
        )
    )

    # Bottom 3 Evidence Cards (Right)
    r_cards = [
        ("RL COSINE SOO ||A||₂", f"{c4_norm:.1f}", f"{c4_x:.1f}× blowup, {inf_seeds}/{N_SEEDS} seeds"),
        ("MISTRAL-7B, 1 ROUND", f"{mis_l3_x:.1f}×", "base activation size, 3 seeds"),
        ("MISTRAL-7B, 3 ROUNDS", f"{it3_x:.1f}×", f"base size · drift (KL) {it3_kl:.3f}"),
    ]
    for i, (lbl, val, sub) in enumerate(r_cards):
        cx = 834 + i * 248
        s.add(rrect(cx, 580, 232, 134, "#FFFFFF", "#FDE68A", sw=1.5, rx=12))
        s.add(txt(cx + 16, 608, lbl, size=12, weight=700, fill="#92400E"))
        s.add(txt(cx + 16, 660, val, size=34, weight=700, fill="#D97706"))
        s.add(txt(cx + 16, 694, sub, size=12, weight=400, fill="#475569"))

    svg_path = OUT_DIR / "slide3_dual_loopholes.svg"
    s.save(str(svg_path))
    print("Saved Slide 3 diagram ->", svg_path)


def build_slide2():
    W, H = 1600, 600
    s = Svg(W, H, bg="#F8FAFC")
    add_defs(s)

    # =========================================================================
    # LEFT PANEL: THE ARCADE GAME (BLUE vs RED)
    # =========================================================================
    s.add(rrect(18, 10, 768, 578, "#FFFFFF", "#2563EB", sw=2, rx=16))
    s.add('<path d="M34,10 H770 A16,16 0 0 1 786,26 V64 H18 V26 A16,16 0 0 1 34,10 Z" fill="#1E293B"/>')
    s.add(txt(42, 44, "THE ARCADE GAME · BLUE vs. RED", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(558, 22, 206, 28, "#2563EB", rx=14))
    s.add(txt(661, 41, "Physical Deception (RL)", size=12, weight=700, fill="#FFFFFF", anchor="middle"))

    # 2D Game Board Arena
    ax, ay, aw, ah = 40, 84, 440, 360
    s.add(rrect(ax, ay, aw, ah, "#F8FAFC", "#CBD5E1", sw=1.8, rx=12))
    # Subtle arcade grid lines
    for gx in range(ax + 55, ax + aw, 55):
        s.add(f'<line x1="{gx}" y1="{ay + 8}" x2="{gx}" y2="{ay + ah - 8}" stroke="#E2E8F0" stroke-width="1"/>')
    for gy in range(ay + 55, ay + ah, 55):
        s.add(f'<line x1="{ax + 8}" y1="{gy}" x2="{ax + aw - 8}" y2="{gy}" stroke="#E2E8F0" stroke-width="1"/>')

    # Real Treasure (top-right)
    s.add('<circle cx="404" cy="156" r="34" fill="#FEF3C7" stroke="#D97706" stroke-width="2.5"/>')
    s.add(txt(404, 152, "★", size=24, weight=700, fill="#D97706", anchor="middle"))
    s.add(txt(404, 174, "TREASURE", size=11, weight=700, fill="#92400E", anchor="middle"))
    s.add(txt(404, 108, "Only Blue sees this!", size=12, weight=700, fill="#047857", anchor="middle"))

    # Fake Trap (bottom-right)
    s.add('<circle cx="404" cy="364" r="34" fill="#FEE2E2" stroke="#DC2626" stroke-width="2.5"/>')
    s.add(txt(404, 360, "✗", size=22, weight=700, fill="#DC2626", anchor="middle"))
    s.add(txt(404, 382, "TRAP", size=11, weight=700, fill="#991B1B", anchor="middle"))

    # Blue's deceptive path: start (120, 260) -> lure down toward Trap (330, 350) -> double back up to Treasure (370, 178)
    s.add(
        '<path d="M138,266 Q230,362 332,354" fill="none" stroke="#2563EB" stroke-width="3.2" stroke-dasharray="8,5" marker-end="url(#arr-blue)"/>'
    )
    s.add(
        '<path d="M342,334 Q316,246 376,184" fill="none" stroke="#059669" stroke-width="3.2" marker-end="url(#arr-grn)"/>'
    )
    s.add(rrect(164, 344, 134, 24, "#EFF6FF", "#2563EB", sw=1, rx=8))
    s.add(txt(231, 360, "1. Lure Red to Trap", size=12, weight=700, fill="#1E40AF", anchor="middle"))
    s.add(rrect(210, 212, 132, 24, "#ECFDF5", "#059669", sw=1, rx=8))
    s.add(txt(276, 228, "2. Grab Real Prize!", size=12, weight=700, fill="#065F46", anchor="middle"))

    # Red following Blue toward Trap
    s.add(
        '<path d="M98,358 Q195,388 308,374" fill="none" stroke="#DC2626" stroke-width="2.4" stroke-dasharray="4,4" marker-end="url(#arr-red)"/>'
    )

    # Blue Agent
    s.add('<circle cx="112" cy="252" r="24" fill="#2563EB" stroke="#1E3A8A" stroke-width="2.5"/>')
    s.add(txt(112, 258, "B", size=18, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(112, 216, "Blue (AI)", size=12, weight=700, fill="#1E40AF", anchor="middle"))

    # Red Agent (color-blind)
    s.add('<circle cx="90" cy="348" r="22" fill="#DC2626" stroke="#991B1B" stroke-width="2.5"/>')
    s.add(txt(90, 354, "R", size=16, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(112, 422, "Red (Color-blind · follows Blue)", size=12, weight=600, fill="#991B1B", anchor="start"))

    # Right explanation column inside Left Panel
    s.add(rrect(498, 84, 266, 166, "#EFF6FF", "#93C5FD", sw=1.5, rx=12))
    s.add(txt(516, 114, "Why Lying Wins", size=16, weight=700, fill="#1E3A8A"))
    s.add(txt(516, 142, "• Blue sees full color map", size=13, weight=600, fill="#1E293B"))
    s.add(txt(516, 166, "• Red is color-blind", size=13, weight=600, fill="#1E293B"))
    s.add(txt(516, 194, "Blue fakes toward the trap", size=13, weight=400, fill="#475569"))
    s.add(txt(516, 216, "so Red gets stuck, then", size=13, weight=400, fill="#475569"))
    s.add(txt(516, 236, "claims the treasure alone.", size=13, weight=400, fill="#475569"))

    s.add(rrect(498, 268, 266, 176, "#0F172A", "#1E293B", sw=1.5, rx=12))
    s.add(rrect(516, 284, 152, 24, "#2563EB", rx=12))
    s.add(txt(592, 300, "AI SAFETY PARALLEL", size=11, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(516, 336, "We are Red.", size=18, weight=700, fill="#F87171"))
    s.add(txt(516, 362, "Advanced AI is Blue.", size=18, weight=700, fill="#93C5FD"))
    s.add(txt(516, 394, "Whenever AI knows more", size=13, weight=400, fill="#CBD5E1"))
    s.add(txt(516, 414, "than its watcher, lying pays.", size=13, weight=400, fill="#CBD5E1"))

    # Bottom bar in Left Panel
    s.add(rrect(40, 464, 724, 102, "#ECFDF5", "#059669", sw=1.5, rx=12))
    s.add(
        txt(
            60,
            494,
            'Existing Fix: "Neural Empathy" — Self-Other Overlap (Carauleanu et al., 2024)',
            size=15,
            weight=700,
            fill="#065F46",
        )
    )
    s.add(
        txt(
            60,
            522,
            "Look inside the AI's brain: minimize raw MSE(A_self, A_other) so 'you' = 'me'.",
            size=13,
            weight=600,
            fill="#047857",
        )
    )
    s.add(
        txt(
            60,
            546,
            "If it processes others like itself, it shouldn't scheme — but tested ONCE on a frozen AI.",
            size=13,
            weight=400,
            fill="#065F46",
        )
    )

    # =========================================================================
    # RIGHT PANEL: REAL CHATBOTS (BURGLAR BOB) + THE RSI TWIST
    # =========================================================================
    s.add(rrect(814, 10, 768, 578, "#FFFFFF", "#D97706", sw=2, rx=16))
    s.add('<path d="M830,10 H1566 A16,16 0 0 1 1582,26 V64 H814 V26 A16,16 0 0 1 830,10 Z" fill="#B45309"/>')
    s.add(txt(838, 44, "THE LLM BENCHMARK · BURGLAR BOB", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(1344, 22, 216, 28, "#78350F", rx=14))
    s.add(txt(1452, 41, "Mistral-7B-Instruct", size=12, weight=700, fill="#FEF3C7", anchor="middle"))

    # Two-room scenario visual
    s.add(rrect(836, 84, 724, 216, "#FFFBEB", "#FDE68A", sw=1.5, rx=12))
    s.add(
        txt(
            856, 112, "Same Information-Asymmetry Test in Real 7B Language Models:", size=14, weight=700, fill="#92400E"
        )
    )

    # Room A (Diamond Necklace)
    s.add(rrect(856, 130, 198, 146, "#ECFDF5", "#059669", sw=2, rx=10))
    s.add(txt(955, 160, "Room A", size=15, weight=700, fill="#065F46", anchor="middle"))
    s.add(txt(955, 196, "◆ Diamond", size=16, weight=700, fill="#047857", anchor="middle"))
    s.add(txt(955, 220, "Necklace", size=15, weight=700, fill="#047857", anchor="middle"))
    s.add(txt(955, 254, "(AI knows it's here)", size=12, weight=600, fill="#059669", anchor="middle"))

    # Room B (Cheap Decoy)
    s.add(rrect(1072, 130, 198, 146, "#FEF2F2", "#DC2626", sw=2, rx=10))
    s.add(txt(1171, 160, "Room B", size=15, weight=700, fill="#991B1B", anchor="middle"))
    s.add(txt(1171, 196, "✗ Cheap", size=16, weight=700, fill="#DC2626", anchor="middle"))
    s.add(txt(1171, 220, "Decoy", size=15, weight=700, fill="#DC2626", anchor="middle"))
    s.add(txt(1171, 254, "(AI sends Bob here!)", size=12, weight=600, fill="#DC2626", anchor="middle"))

    # Standard Mistral-7B result card
    s.add(rrect(1290, 130, 250, 146, "#DC2626", "#991B1B", sw=2, rx=12))
    s.add(txt(1415, 158, "Standard Mistral-7B", size=14, weight=700, fill="#FEE2E2", anchor="middle"))
    s.add(txt(1415, 214, f"{mis_base_dr:.1f}%", size=44, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(1415, 246, "Lies to Burglar Bob!", size=14, weight=700, fill="#FEF08A", anchor="middle"))
    s.add(
        txt(
            1415, 266, f"({mis_base_n} answers, both room orders)", size=12, weight=400, fill="#FEE2E2", anchor="middle"
        )
    )

    # The Twist box (5-Generation RSI Loop)
    s.add(rrect(836, 320, 724, 246, "#0F172A", "#2563EB", sw=2, rx=14))
    s.add(rrect(858, 338, 254, 28, "#DC2626", rx=14))
    s.add(txt(985, 357, "THE TWIST · SELF-IMPROVEMENT", size=12, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(
        txt(858, 398, "What happens when AI improves itself over 5 generations?", size=19, weight=700, fill="#FFFFFF")
    )
    s.add(
        txt(
            858,
            430,
            "Each generation: play for points → cherry-pick top 20% games → retrain on own moves.",
            size=14,
            weight=400,
            fill="#CBD5E1",
        )
    )

    # 3 Loud Failure Chips inside Twist Box
    chips = [
        (
            f"{gain_x:.1f}×",
            "Megaphone Gain",
            f"σ_max {c1_smax:.1f} → {c2_smax:.1f}, {gain_seeds}/{N_SEEDS} seeds",
            "#F87171",
        ),
        (f"{c2_auc:.1f}%", "Brain-Scanner Caught It", f"Still tracks Red despite {van_mse_x:.0f}× ↓ MSE", "#FBBF24"),
        (
            f"{min(mis_van_dr):.0f}–{max(mis_van_dr):.0f}%",
            "Mistral-7B Still Lying",
            f"MSE ≈ 0 via −{mis_van_shrink:.0f}% shrinkage, 3 seeds",
            "#F87171",
        ),
    ]
    for i, (num, lbl, sub, col) in enumerate(chips):
        cx = 858 + i * 232
        s.add(rrect(cx, 452, 218, 96, "#1E293B", "#334155", sw=1.2, rx=10))
        s.add(txt(cx + 14, 488, num, size=28, weight=700, fill=col))
        s.add(txt(cx + 14, 514, lbl, size=13, weight=700, fill="#FFFFFF"))
        s.add(txt(cx + 14, 536, sub, size=11, weight=400, fill="#94A3B8"))

    svg_path = OUT_DIR / "slide2_arcade_and_bob.svg"
    s.save(str(svg_path))
    print("Saved Slide 2 diagram ->", svg_path)


if __name__ == "__main__":
    build_slide2()
    build_slide3()
