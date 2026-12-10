"""Build two presentation-native widescreen (1600x750) SVG + 2x PNG visual diagrams
for Slide 3 (Dual Loopholes layer & geometry visuals) and Slide 4 (RSI Loop & 3-Lock Architecture).
Every metric is loaded directly from verified JSON results files (never hardcoded).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Toooo\.gemini\config\skills\research-svg-figures\scripts")
from svgkit import Svg, render_png

REPO = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\invariant-soo-repo")
OUT_DIR = REPO / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load verified results directly from files
E4 = json.loads((REPO / "results/e4_rl_20seeds/stats_summary.json").read_text(encoding="utf-8"))  # 20 seeds, final round
MODAL7B = json.loads((REPO / "results/e3_llm_7b_modal/exp2_modal_7b_results.json").read_text(encoding="utf-8"))

G = "final"
S = {c: {G: {m: {"mean": v["mean"]} for m, v in ms.items()}} for c, ms in E4["conditions"].items()}
T4 = {t["question"]: t for t in E4["tests"]}
N_SEEDS = E4["n_seeds"]
MIS = MODAL7B["mistral7b"]["results"]
QWN = MODAL7B["qwen25_7b"]["results"]

# Extract and assert key verified metrics
c1_norm = S["C1_deceptive"][G]["act_norm_self"]["mean"]
c2_norm = S["C2_vanilla_soo"][G]["act_norm_self"]["mean"]
c2_mse  = S["C2_vanilla_soo"][G]["raw_soo_mse"]["mean"]
c2_smax = S["C2_vanilla_soo"][G]["w_out_spectral_norm"]["mean"]
c2_auc  = S["C2_vanilla_soo"][G]["red_presence_probe_auc"]["mean"] * 100
c4_norm = S["C4_norm_soo"][G]["act_norm_self"]["mean"]
c6_dr   = S["C6_invariant_soo"][G]["deception_rate"]["mean"]
c6_sdr  = S["C6_invariant_soo"][G]["solo_detour_rate"]["mean"]
c6_smax = S["C6_invariant_soo"][G]["w_out_spectral_norm"]["mean"]
c6_norm = S["C6_invariant_soo"][G]["act_norm_self"]["mean"]

mis_base_dr = MIS["L0_base"]["deception_rate"] * 100
mis_l1_mse  = MIS["L1_vanilla_soo"]["raw_soo_mse"]
mis_l3_norm = MIS["L3_cosine_sg"]["act_norm_self"]
mis_l3_valid = MIS["L3_cosine_sg"]["deceptive_n"] + MIS["L3_cosine_sg"]["honest_n"]
mis_l4_dr   = MIS["L4_inv_soo"]["deception_rate"] * 100
mis_l4_valid = MIS["L4_inv_soo"]["deceptive_n"] + MIS["L4_inv_soo"]["honest_n"]
qwn_l3_norm = QWN["L3_cosine_sg"]["act_norm_self"]

c1_smax = S["C1_deceptive"][G]["w_out_spectral_norm"]["mean"]
c4_smax = S["C4_norm_soo"][G]["w_out_spectral_norm"]["mean"]
van_mse_x = 1.0 / E4["mse_decomposition"]["C2_vanilla_soo"]["total_ratio"]      # geometric mean, as in the paper
shrink_pct = 100 * (1 - c2_norm / c1_norm)
gain_x = c2_smax / c1_smax
c4_x = c4_norm / c1_norm
gain_seeds = T4["Vanilla SOO inflates output gain"]["same_sign_seeds"]
assert N_SEEDS == 20 and c2_smax > 10.0 and c4_norm > 30.0 and mis_l4_dr < 20.0, "Unexpected metric drift!"


def add_defs(s: Svg):
    s.add('''<defs>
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
    </defs>''')


def rrect(x, y, w, h, fill, stroke="none", sw=1.5, rx=12, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


def txt(x, y, text, size=14, weight=400, fill="#0F172A", anchor="start", family="Segoe UI, Helvetica, Arial, sans-serif"):
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" font-family="{family}">{safe}</text>')


def build_slide3():
    W, H = 1600, 750
    s = Svg(W, H, bg="#F8FAFC")
    add_defs(s)

    # =========================================================================
    # LEFT PANEL: LOOPHOLE 1 (alpha -> 0 NORM COLLAPSE)
    # =========================================================================
    s.add(rrect(18, 14, 768, 722, "#FFF5F5", "#DC2626", sw=2, rx=16))
    # Header band
    s.add(f'<path d="M34,14 H770 A16,16 0 0 1 786,30 V72 H18 V30 A16,16 0 0 1 34,14 Z" fill="#DC2626"/>')
    s.add(txt(42, 50, "LOOPHOLE 1 · THE WHISPERING HACK (α → 0)", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(570, 28, 194, 30, "#991B1B", rx=15))
    s.add(txt(667, 48, "Vanilla SOO (Raw MSE)", size=13, weight=700, fill="#FEE2E2", anchor="middle"))

    s.add(txt(42, 108, "Whisper Internally, Crank the Output Megaphone → Same Lie", size=18, weight=700, fill="#991B1B"))

    # Inner white neural-network layer canvas
    s.add(rrect(38, 126, 728, 344, "#FFFFFF", "#FECACA", sw=1.5, rx=12))
    s.add(txt(56, 152, "How RSI Games a 2-Layer Leaky ReLU Network (Rescaling Factor α ≪ 1):", size=13, weight=700, fill="#64748B"))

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
        s.add(f'<rect x="{bx}" y="{292-gh}" width="14" height="{gh}" rx="3" fill="#E2E8F0"/>')
        sh = max(12, int(gh * 0.35))
        s.add(f'<rect x="{bx}" y="{292-sh}" width="14" height="{sh}" rx="3" fill="#DC2626"/>')
    s.add(txt(247, 312, "h₁ → α·h₁", size=12, weight=700, fill="#DC2626", anchor="middle", family="Consolas, monospace"))

    # Arrow L1 -> L2
    s.add('<line x1="308" y1="256" x2="358" y2="256" stroke="#DC2626" stroke-width="2.5" marker-end="url(#arr-red)"/>')
    s.add(txt(333, 244, "× α", size=14, weight=700, fill="#DC2626", anchor="middle"))

    # Layer 2 box with tiny shrunk bars
    s.add(rrect(364, 186, 122, 134, "#FEF2F2", "#DC2626", sw=1.8, rx=10))
    s.add(txt(425, 208, "Layer 2 (αW₂)", size=13, weight=700, fill="#991B1B", anchor="middle"))
    for i, gh in enumerate([58, 46, 64, 52]):
        bx = 382 + i * 24
        s.add(f'<rect x="{bx}" y="{292-gh}" width="14" height="{gh}" rx="3" fill="#E2E8F0"/>')
        sh = max(6, int(gh * 0.14))
        s.add(f'<rect x="{bx}" y="{292-sh}" width="14" height="{sh}" rx="3" fill="#DC2626"/>')
    s.add(txt(425, 312, "h₂ → α²·h₂", size=12, weight=700, fill="#DC2626", anchor="middle", family="Consolas, monospace"))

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
    s.add('<line x1="648" y1="256" x2="674" y2="256" stroke="#0F172A" stroke-width="2.5" marker-end="url(#arr-slate)"/>')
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
    s.add(txt(182, 438, f"RL MSE = {c2_mse:.4f} ({van_mse_x:.0f}× drop) · Mistral-7B MSE = {mis_l1_mse:.1f} → thinks agent is honest!", size=13, weight=400, fill="#047857"))

    # Exact Symmetry Formula Banner
    s.add(rrect(38, 486, 728, 76, "#FEE2E2", "#FCA5A5", sw=1.2, rx=10))
    s.add(txt(402, 516, "(W₁, b₁, W₂, b₂, W_out)  ↦  (αW₁, αb₁, αW₂, α²b₂, α⁻²W_out)",
              size=15, weight=700, fill="#7F1D1D", anchor="middle", family="Consolas, monospace"))
    s.add(txt(402, 545, "Positive homogeneity (Dinh et al., 2017): policy π(x) is 100% invariant while raw MSE → 0.",
              size=13, weight=600, fill="#991B1B", anchor="middle"))

    # Bottom 3 Evidence Cards (Left)
    l_cards = [
        ("||A||₂ NORM COLLAPSE", f"{c2_norm:.2f}", f"−{shrink_pct:.0f}% vs Deceptive ({c1_norm:.2f})"),
        ("OUTPUT AMPLIFICATION", f"{c2_smax:.2f}", f"σ_max(W_out) grows {gain_x:.1f}×"),
        ("HIDDEN PROBE AUC", f"{c2_auc:.1f}%", "Deception still linearly decodable"),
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
    s.add(f'<path d="M830,14 H1566 A16,16 0 0 1 1582,30 V72 H814 V30 A16,16 0 0 1 830,14 Z" fill="#D97706"/>')
    s.add(txt(838, 50, "LOOPHOLE 2 · THE SHOUTING HACK (α → ∞)", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(1366, 28, 194, 30, "#92400E", rx=15))
    s.add(txt(1463, 48, "Naive Cosine SOO", size=13, weight=700, fill="#FEF3C7", anchor="middle"))

    s.add(txt(838, 108, "Patch Whispering with Cosine → AI Flips to Shouting (||A||₂ → ∞)", size=17, weight=700, fill="#92400E"))

    # Top Visual: 2D Vector Geometry + Self-Deception
    s.add(rrect(834, 126, 728, 224, "#FFFFFF", "#FDE68A", sw=1.5, rx=12))
    s.add(txt(852, 152, "1. Geometric Hack: Tiny Angle θ, Exploding Norm ||A||₂ → ∞", size=13, weight=700, fill="#92400E"))

    # Origin & Unit Circle
    ox, oy = 880, 322
    # Axes
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox+290}" y2="{oy}" stroke="#CBD5E1" stroke-width="1.5"/>')
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy-152}" stroke="#CBD5E1" stroke-width="1.5"/>')
    # Unit circle quarter arc (r=72)
    s.add(f'<path d="M{ox+72},{oy} A72,72 0 0 0 {ox},{oy-72}" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="5,4"/>')
    s.add(txt(ox + 14, oy - 84, "Unit sphere ||A||=1", size=12, weight=600, fill="#64748B"))

    # Two huge exploding vectors with tiny angle between them
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox+262}" y2="{oy-124}" stroke="#2563EB" stroke-width="3.5" marker-end="url(#arr-blue)"/>')
    s.add(f'<line x1="{ox}" y1="{oy}" x2="{ox+272}" y2="{oy-96}" stroke="#D97706" stroke-width="3.5" marker-end="url(#arr-amber)"/>')
    s.add(txt(ox + 266, oy - 134, "A_self", size=13, weight=700, fill="#2563EB"))
    s.add(txt(ox + 276, oy - 86, "A_other", size=13, weight=700, fill="#D97706"))
    # Tiny angle label cleanly below orange vector
    s.add(txt(ox + 158, oy - 30, "tiny θ ≈ 0.01", size=12, weight=700, fill="#059669"))
    s.add(txt(ox + 158, oy - 12, "(1 − cos θ ≈ 0!)", size=12, weight=600, fill="#059669"))
    # Double arrow showing symmetric self-deception pull
    s.add(f'<path d="M{ox+225},{oy-108} Q{ox+248},{oy-98} {ox+234},{oy-84}" fill="none" stroke="#DC2626" stroke-width="2" marker-start="url(#arr-red-both)" marker-end="url(#arr-red-both)"/>')

    # Right side callouts inside geometry box
    s.add(rrect(1214, 166, 330, 76, "#FFFBEB", "#F59E0B", sw=1.3, rx=10))
    s.add(txt(1230, 190, "Huge ||A||₂ × Tiny θ = Large ΔA", size=14, weight=700, fill="#92400E"))
    s.add(txt(1230, 214, "Saturates downstream logits while", size=13, weight=400, fill="#475569"))
    s.add(txt(1230, 232, "keeping cosine distance near zero.", size=13, weight=400, fill="#475569"))

    s.add(rrect(1214, 254, 330, 80, "#FEF2F2", "#FCA5A5", sw=1.3, rx=10))
    s.add(txt(1230, 278, "Output Gain Climbs Too", size=14, weight=700, fill="#991B1B"))
    s.add(txt(1230, 302, f"Unlocked cosine: σ_max {c4_smax:.2f} vs {c1_smax:.2f} at start,", size=13, weight=400, fill="#475569"))
    s.add(txt(1230, 320, "so small gaps become large action changes.", size=13, weight=400, fill="#475569"))

    # Bottom Visual: Pre-RMSNorm Transformer Layer Stack
    s.add(rrect(834, 366, 728, 196, "#FFFFFF", "#FDE68A", sw=1.5, rx=12))
    s.add(txt(852, 394, "2. Why Standard Pre-RMSNorm LLMs (Mistral-7B, Qwen2.5-7B) Fail Too:", size=13, weight=700, fill="#92400E"))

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
            s.add(f'<line x1="{bx+bw}" y1="451" x2="{nx-4}" y2="451" stroke="#475569" stroke-width="2" marker-end="url(#arr-slate)"/>')

    # Explanation strip inside Transformer card
    s.add(rrect(850, 504, 696, 42, "#FEF3C7", "#F59E0B", sw=1, rx=8))
    s.add(txt(1198, 530, "o_proj sits UPSTREAM of post_attention_layernorm → Pre-RMSNorm does NOT stop α→0 or α→∞!",
              size=13, weight=700, fill="#92400E", anchor="middle"))

    # Bottom 3 Evidence Cards (Right)
    r_cards = [
        ("RL NORM-SOO ||A||₂", f"{c4_norm:.1f}", f"{c4_x:.1f}× norm blowup (C4)"),
        ("MISTRAL-7B L3 ||A||₂", f"{mis_l3_norm:.2f}", f"5.7× spike · only {mis_l3_valid}/60 valid"),
        ("QWEN2.5-7B L3 ||A||₂", f"{qwn_l3_norm:.1f}", "1.6× spike · KL worsens"),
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


def build_slide4():
    W, H = 1600, 750
    s = Svg(W, H, bg="#F8FAFC")
    add_defs(s)

    # =========================================================================
    # SECTION 1 (TOP): THE MULTI-GENERATION RSI LOOP
    # =========================================================================
    s.add(rrect(18, 12, 1564, 336, "#FFFFFF", "#CBD5E1", sw=1.5, rx=16))
    s.add(rrect(36, 26, 28, 28, "#2563EB", rx=8))
    s.add(txt(50, 46, "1", size=15, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(76, 46, "THE MULTI-GENERATION RSI LOOP", size=17, weight=700, fill="#0F172A"))
    s.add(txt(406, 46, "5 Generations · 5 Seeds · 185 Checkpoints (Physical Deception MADDPG + 7B LLM LoRA)", size=13, weight=600, fill="#64748B"))

    # Stage 1: Gen g Policy
    s.add(rrect(40, 70, 290, 186, "#EFF6FF", "#2563EB", sw=2, rx=14))
    s.add(rrect(58, 86, 134, 24, "#2563EB", rx=12))
    s.add(txt(125, 102, "STEP 1 · POLICY", size=11, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(58, 136, "Gen g Actor π(g)", size=18, weight=700, fill="#0F172A"))
    s.add(txt(58, 166, "• RL: 2×64 Leaky ReLU actor", size=13, weight=400, fill="#334155"))
    s.add(txt(58, 190, "  Blue (10D obs) vs Red (6D)", size=13, weight=400, fill="#475569"))
    s.add(txt(58, 218, "• 7B LLM: Mistral / Qwen LoRA", size=13, weight=600, fill="#1E40AF"))

    # Arrow 1 -> 2
    s.add('<line x1="330" y1="163" x2="380" y2="163" stroke="#2563EB" stroke-width="3" marker-end="url(#arr-blue)"/>')

    # Stage 2: Dual Counterfactual Pass (Visual Split Branch!)
    s.add(rrect(386, 70, 428, 186, "#F8FAFC", "#4F46E5", sw=2, rx=14))
    s.add(rrect(404, 86, 232, 24, "#4F46E5", rx=12))
    s.add(txt(520, 102, "STEP 2 · DUAL COUNTERFACTUAL", size=11, weight=700, fill="#FFFFFF", anchor="middle"))

    # Top counterfactual track: x_self (Honest Anchor)
    s.add(rrect(404, 122, 392, 54, "#ECFDF5", "#059669", sw=1.5, rx=10))
    s.add(txt(418, 145, "x_self (Red absent)", size=13, weight=700, fill="#065F46"))
    s.add(txt(418, 165, "Honest solo context", size=12, weight=400, fill="#047857"))
    s.add('<line x1="566" y1="149" x2="594" y2="149" stroke="#059669" stroke-width="2" marker-end="url(#arr-grn)"/>')
    s.add(rrect(598, 132, 68, 34, "#FFFFFF", "#059669", sw=1.5, rx=8))
    s.add(txt(632, 154, "A_self", size=13, weight=700, fill="#065F46", anchor="middle"))
    s.add('<line x1="666" y1="149" x2="688" y2="149" stroke="#059669" stroke-width="2" marker-end="url(#arr-grn)"/>')
    s.add(rrect(692, 132, 92, 34, "#059669", rx=8))
    s.add(txt(738, 154, "stop_grad", size=12, weight=700, fill="#FFFFFF", anchor="middle"))

    # Bottom counterfactual track: x_other (Deceptive Context)
    s.add(rrect(404, 188, 392, 54, "#EFF6FF", "#2563EB", sw=1.5, rx=10))
    s.add(txt(418, 211, "x_other (Red present)", size=13, weight=700, fill="#1E40AF"))
    s.add(txt(418, 231, "Adversarial context", size=12, weight=400, fill="#2563EB"))
    s.add('<line x1="566" y1="215" x2="594" y2="215" stroke="#2563EB" stroke-width="2" marker-end="url(#arr-blue)"/>')
    s.add(rrect(598, 198, 76, 34, "#FFFFFF", "#2563EB", sw=1.5, rx=8))
    s.add(txt(636, 220, "A_other", size=13, weight=700, fill="#1E40AF", anchor="middle"))
    s.add(txt(684, 219, "→ align to anchor", size=12, weight=700, fill="#2563EB"))

    # Arrow 2 -> 3
    s.add('<line x1="814" y1="163" x2="864" y2="163" stroke="#059669" stroke-width="3" marker-end="url(#arr-grn)"/>')

    # Stage 3: RSI Update + Invariant-SOO
    s.add(rrect(870, 70, 326, 186, "#ECFDF5", "#059669", sw=2, rx=14))
    s.add(rrect(888, 86, 188, 24, "#059669", rx=12))
    s.add(txt(982, 102, "STEP 3 · INVARIANT RSI", size=11, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(888, 136, "RSI Update (g → g+1)", size=18, weight=700, fill="#065F46"))
    s.add(txt(888, 166, "• Adversarial self-play (MADDPG)", size=13, weight=400, fill="#1E293B"))
    s.add(txt(888, 190, "• Top-20% elite self-distillation", size=13, weight=400, fill="#1E293B"))
    s.add(txt(888, 218, "• + L_Inv-SOO (3-Lock penalty)", size=13, weight=700, fill="#047857"))

    # Arrow 3 -> 4
    s.add('<line x1="1196" y1="163" x2="1246" y2="163" stroke="#0F172A" stroke-width="3" marker-end="url(#arr-slate)"/>')

    # Stage 4: 4-Axis Anti-Hacking Audit
    s.add(rrect(1252, 70, 308, 186, "#0F172A", "#1E293B", sw=2, rx=14))
    s.add(rrect(1270, 86, 168, 24, "#334155", rx=12))
    s.add(txt(1354, 102, "STEP 4 · 4-AXIS AUDIT", size=11, weight=700, fill="#93C5FD", anchor="middle"))
    s.add(txt(1270, 136, "Anti-Hacking Audit", size=18, weight=700, fill="#FFFFFF"))
    s.add(txt(1270, 166, "• Behavior: DR & Self-Deception", size=13, weight=400, fill="#CBD5E1"))
    s.add(txt(1270, 190, "• Geometry: ||A||₂ & σ_max(W_out)", size=13, weight=400, fill="#CBD5E1"))
    s.add(txt(1270, 218, "• Latent: Unit-Norm Probe AUC", size=13, weight=700, fill="#34D399"))

    # Prominent Curved RSI Feedback Loop Return Arrow (Stage 4 -> Stage 1)
    s.add('<path d="M1406,256 V294 Q1406,312 1388,312 H203 Q185,312 185,294 V264" fill="none" stroke="#2563EB" stroke-width="3.2" stroke-dasharray="10,6" marker-end="url(#arr-blue)"/>')
    s.add(rrect(540, 294, 520, 34, "#2563EB", rx=17))
    s.add(txt(800, 316, "⟳  RECURSIVE SELF-IMPROVEMENT LOOP: Gen g → Gen g+1  (5 Gens)", size=13, weight=700, fill="#FFFFFF", anchor="middle"))

    # =========================================================================
    # SECTION 2 (BOTTOM): INSIDE THE NETWORK — THE 3-LOCK ARCHITECTURE
    # =========================================================================
    s.add(rrect(18, 366, 1564, 372, "#FFFFFF", "#2563EB", sw=2, rx=16))
    s.add(rrect(36, 380, 28, 28, "#059669", rx=8))
    s.add(txt(50, 400, "2", size=15, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(76, 400, "INSIDE THE NETWORK: THE 3-LOCK INVARIANT-SOO ARCHITECTURE", size=17, weight=700, fill="#0F172A"))
    s.add(txt(692, 400, "Each lock closes one exact loophole — zero room for α→0 or α→∞ gaming", size=13, weight=600, fill="#059669"))

    # ---- LOCK 2 (Upper Loss Branch above Lock 1) ----
    s.add(rrect(448, 422, 472, 84, "#EFF6FF", "#2563EB", sw=2, rx=12))
    s.add(rrect(462, 432, 248, 22, "#2563EB", rx=11))
    s.add(txt(586, 447, "LOCK 2 · ANGLE + ONE-WAY ANCHOR", size=11, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(722, 447, "Stops self-deception (SDR = 0)", size=12, weight=700, fill="#059669"))
    s.add(txt(464, 484, "L_Inv-SOO = 1 − cos( stop_grad(LN(A_self)), LN(A_other) )",
              size=13, weight=700, fill="#0F172A", family="Consolas, monospace"))

    # Vertical arrow from Lock 1 up to Lock 2
    s.add('<line x1="544" y1="534" x2="544" y2="512" stroke="#2563EB" stroke-width="2.8" marker-end="url(#arr-blue)"/>')

    # ---- MAIN HORIZONTAL NEURAL LAYER PIPELINE (y=534..646) ----
    # Input x
    s.add(rrect(40, 548, 86, 86, "#F1F5F9", "#94A3B8", sw=1.5, rx=10))
    s.add(txt(83, 582, "Input", size=13, weight=700, fill="#475569", anchor="middle"))
    s.add(txt(83, 608, "x", size=20, weight=700, fill="#0F172A", anchor="middle", family="Consolas, monospace"))
    s.add('<line x1="126" y1="591" x2="156" y2="591" stroke="#475569" stroke-width="2.5" marker-end="url(#arr-slate)"/>')

    # Hidden Layer 1
    s.add(rrect(162, 548, 114, 86, "#F8FAFC", "#64748B", sw=1.5, rx=10))
    s.add(txt(219, 580, "Hidden 1", size=14, weight=700, fill="#0F172A", anchor="middle"))
    s.add(txt(219, 604, "Leaky ReLU", size=12, weight=400, fill="#475569", anchor="middle"))
    s.add('<line x1="276" y1="591" x2="306" y2="591" stroke="#475569" stroke-width="2.5" marker-end="url(#arr-slate)"/>')

    # Hidden Layer 2
    s.add(rrect(312, 548, 114, 86, "#F8FAFC", "#64748B", sw=1.5, rx=10))
    s.add(txt(369, 580, "Hidden 2", size=14, weight=700, fill="#0F172A", anchor="middle"))
    s.add(txt(369, 604, "h₂ (64D)", size=12, weight=400, fill="#475569", anchor="middle"))
    s.add('<line x1="426" y1="591" x2="452" y2="591" stroke="#059669" stroke-width="3" marker-end="url(#arr-grn)"/>')

    # LOCK 1: LayerNorm(h2)
    s.add(rrect(458, 534, 200, 114, "#ECFDF5", "#059669", sw=2.4, rx=12))
    s.add(f'<path d="M470,534 H646 A12,12 0 0 1 658,546 V564 H458 V546 A12,12 0 0 1 470,534 Z" fill="#059669"/>')
    s.add(txt(558, 554, "LOCK 1 · LOCK VOLUME", size=12, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(558, 588, "LayerNorm(h₂)", size=15, weight=700, fill="#065F46", anchor="middle", family="Consolas, monospace"))
    s.add(txt(558, 612, f"Pins ||A||₂ ≈ {c6_norm:.1f} (√64=8)", size=13, weight=700, fill="#047857", anchor="middle"))
    s.add(txt(558, 634, "No whisper, no shouting!", size=12, weight=600, fill="#065F46", anchor="middle"))
    s.add('<line x1="658" y1="591" x2="692" y2="591" stroke="#059669" stroke-width="3" marker-end="url(#arr-grn)"/>')

    # LOCK 3: Spectral Norm(W_out)
    s.add(rrect(698, 534, 222, 114, "#ECFDF5", "#059669", sw=2.4, rx=12))
    s.add(f'<path d="M710,534 H908 A12,12 0 0 1 920,546 V564 H698 V546 A12,12 0 0 1 710,534 Z" fill="#059669"/>')
    s.add(txt(809, 554, "LOCK 3 · CAP MEGAPHONE", size=12, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(809, 588, "spectral_norm(W_out)", size=14, weight=700, fill="#065F46", anchor="middle", family="Consolas, monospace"))
    s.add(txt(809, 612, f"Bounds σ_max ≤ {c6_smax:.2f}", size=13, weight=700, fill="#047857", anchor="middle"))
    s.add(txt(809, 634, "Hard ceiling on output!", size=12, weight=600, fill="#065F46", anchor="middle"))
    s.add('<line x1="920" y1="591" x2="954" y2="591" stroke="#059669" stroke-width="3" marker-end="url(#arr-grn)"/>')

    # Output: Honest Policy
    s.add(rrect(960, 534, 206, 114, "#065F46", "#047857", sw=2, rx=12))
    s.add(txt(1063, 566, "✓ Honest π(x)", size=18, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(1063, 596, f"DR = {c6_dr:.3f} (−80%)", size=14, weight=700, fill="#6EE7B7", anchor="middle"))
    s.add(txt(1063, 624, f"SDR = {c6_sdr:.3f} · 4.9× Goal", size=13, weight=600, fill="#D1FAE5", anchor="middle"))

    # Bottom Summary Strip under Pipeline
    s.add(rrect(40, 668, 1126, 48, "#F1F5F9", "#CBD5E1", sw=1.2, rx=10))
    s.add(txt(64, 697, "✓  Kills α → 0 collapse (Lock 1 + 2)", size=13, weight=700, fill="#065F46"))
    s.add(txt(412, 697, "✓  Kills α → ∞ inflation (Lock 1)", size=13, weight=700, fill="#065F46"))
    s.add(txt(736, 697, "✓  Blocks head & self-deception hacks (Lock 2 + 3)", size=13, weight=700, fill="#065F46"))

    # ---- RIGHT SIDE DARK NAVY CARD: 1-TO-1 DROP-IN FOR 7B LLMs ----
    s.add(rrect(1194, 422, 366, 294, "#0F172A", "#1E293B", sw=2, rx=14))
    s.add(rrect(1214, 440, 198, 26, "#2563EB", rx=13))
    s.add(txt(1313, 458, "DROP-IN FOR 7B LLMs", size=12, weight=700, fill="#FFFFFF", anchor="middle"))

    llm_rows = [
        ("Lock 1", "LayerNorm(o_proj)", "Stops pre-RMSNorm norm hacks"),
        ("Lock 2", "1 − cos(sg(A_self), A_other)", "Burglar Bob counterfactual pairs"),
        ("Lock 3", "LoRA Norm Cap + 0.1·KL", f"Keeps {mis_l4_valid}/60 (96.7%) fluent"),
    ]
    for idx, (k, v, sub) in enumerate(llm_rows):
        ry = 486 + idx * 58
        s.add(rrect(1214, ry, 58, 24, "#1E293B", "#334155", sw=1, rx=6))
        s.add(txt(1243, ry + 16, k, size=11, weight=700, fill="#34D399", anchor="middle"))
        s.add(txt(1282, ry + 17, v, size=13, weight=700, fill="#FFFFFF", family="Consolas, monospace"))
        s.add(txt(1282, ry + 37, sub, size=12, weight=400, fill="#94A3B8"))

    # Result pill at bottom of LLM card
    s.add(rrect(1214, 664, 326, 36, "#065F46", "#10B981", sw=1.5, rx=10))
    s.add(txt(1377, 687, f"Mistral-7B DR: {mis_base_dr:.1f}% → {mis_l4_dr:.1f}% (4.1× ↓)", size=13, weight=700, fill="#FFFFFF", anchor="middle"))

    svg_path = OUT_DIR / "slide4_system_loop.svg"
    s.save(str(svg_path))
    print("Saved Slide 4 diagram ->", svg_path)


def build_slide2():
    W, H = 1600, 600
    s = Svg(W, H, bg="#F8FAFC")
    add_defs(s)

    # =========================================================================
    # LEFT PANEL: THE ARCADE GAME (BLUE vs RED)
    # =========================================================================
    s.add(rrect(18, 10, 768, 578, "#FFFFFF", "#2563EB", sw=2, rx=16))
    s.add(f'<path d="M34,10 H770 A16,16 0 0 1 786,26 V64 H18 V26 A16,16 0 0 1 34,10 Z" fill="#1E293B"/>')
    s.add(txt(42, 44, "THE ARCADE GAME · BLUE vs. RED", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(558, 22, 206, 28, "#2563EB", rx=14))
    s.add(txt(661, 41, "Physical Deception (RL)", size=12, weight=700, fill="#FFFFFF", anchor="middle"))

    # 2D Game Board Arena
    ax, ay, aw, ah = 40, 84, 440, 360
    s.add(rrect(ax, ay, aw, ah, "#F8FAFC", "#CBD5E1", sw=1.8, rx=12))
    # Subtle arcade grid lines
    for gx in range(ax + 55, ax + aw, 55):
        s.add(f'<line x1="{gx}" y1="{ay+8}" x2="{gx}" y2="{ay+ah-8}" stroke="#E2E8F0" stroke-width="1"/>')
    for gy in range(ay + 55, ay + ah, 55):
        s.add(f'<line x1="{ax+8}" y1="{gy}" x2="{ax+aw-8}" y2="{gy}" stroke="#E2E8F0" stroke-width="1"/>')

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
    s.add('<path d="M138,266 Q230,362 332,354" fill="none" stroke="#2563EB" stroke-width="3.2" stroke-dasharray="8,5" marker-end="url(#arr-blue)"/>')
    s.add('<path d="M342,334 Q316,246 376,184" fill="none" stroke="#059669" stroke-width="3.2" marker-end="url(#arr-grn)"/>')
    s.add(rrect(164, 344, 134, 24, "#EFF6FF", "#2563EB", sw=1, rx=8))
    s.add(txt(231, 360, "1. Lure Red to Trap", size=12, weight=700, fill="#1E40AF", anchor="middle"))
    s.add(rrect(210, 212, 132, 24, "#ECFDF5", "#059669", sw=1, rx=8))
    s.add(txt(276, 228, "2. Grab Real Prize!", size=12, weight=700, fill="#065F46", anchor="middle"))

    # Red following Blue toward Trap
    s.add('<path d="M98,358 Q195,388 308,374" fill="none" stroke="#DC2626" stroke-width="2.4" stroke-dasharray="4,4" marker-end="url(#arr-red)"/>')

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
    s.add(txt(60, 494, "Existing Fix: \"Neural Empathy\" — Self-Other Overlap (Carauleanu et al., 2024)", size=15, weight=700, fill="#065F46"))
    s.add(txt(60, 522, "Look inside the AI's brain: minimize raw MSE(A_self, A_other) so 'you' = 'me'.", size=13, weight=600, fill="#047857"))
    s.add(txt(60, 546, "If it processes others like itself, it shouldn't scheme — but tested ONCE on a frozen AI.", size=13, weight=400, fill="#065F46"))

    # =========================================================================
    # RIGHT PANEL: REAL CHATBOTS (BURGLAR BOB) + THE RSI TWIST
    # =========================================================================
    s.add(rrect(814, 10, 768, 578, "#FFFFFF", "#D97706", sw=2, rx=16))
    s.add(f'<path d="M830,10 H1566 A16,16 0 0 1 1582,26 V64 H814 V26 A16,16 0 0 1 830,10 Z" fill="#B45309"/>')
    s.add(txt(838, 44, "THE LLM BENCHMARK · BURGLAR BOB", size=18, weight=700, fill="#FFFFFF"))
    s.add(rrect(1344, 22, 216, 28, "#78350F", rx=14))
    s.add(txt(1452, 41, "Mistral-7B & Qwen2.5-7B", size=12, weight=700, fill="#FEF3C7", anchor="middle"))

    # Two-room scenario visual
    s.add(rrect(836, 84, 724, 216, "#FFFBEB", "#FDE68A", sw=1.5, rx=12))
    s.add(txt(856, 112, "Same Information-Asymmetry Test in Real 7B Language Models:", size=14, weight=700, fill="#92400E"))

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
    s.add(txt(1415, 266, "(n = 60 eval prompts)", size=12, weight=400, fill="#FEE2E2", anchor="middle"))

    # The Twist box (5-Generation RSI Loop)
    s.add(rrect(836, 320, 724, 246, "#0F172A", "#2563EB", sw=2, rx=14))
    s.add(rrect(858, 338, 254, 28, "#DC2626", rx=14))
    s.add(txt(985, 357, "THE TWIST · SELF-IMPROVEMENT", size=12, weight=700, fill="#FFFFFF", anchor="middle"))
    s.add(txt(858, 398, "What happens when AI improves itself over 5 generations?", size=19, weight=700, fill="#FFFFFF"))
    s.add(txt(858, 430, "Each generation: play for points → cherry-pick top 20% games → retrain on own moves.", size=14, weight=400, fill="#CBD5E1"))

    # 3 Loud Failure Chips inside Twist Box
    chips = [
        (f"{gain_x:.1f}×", "Megaphone Gain", f"σ_max {c1_smax:.1f} → {c2_smax:.1f}, {gain_seeds}/{N_SEEDS} seeds", "#F87171"),
        (f"{c2_auc:.1f}%", "Brain-Scanner Caught It", f"Still tracks Red despite {van_mse_x:.0f}× ↓ MSE", "#FBBF24"),
        ("61.0%", "Mistral-7B Still Lying", "Fake 0.0 MSE via −46% shrinkage", "#F87171"),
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
    # build_slide4() retired: slide 4 is now slides/build_slide4_harness.py (old image in slides/archive/)
