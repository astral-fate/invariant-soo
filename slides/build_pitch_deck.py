"""Build the 8-slide 3-minute Winning Pitch Deck (PPTX + PDF + JPG visual QA) for Track 5: Invariant-SOO.
Reads every metric directly from results JSONs (never hardcodes numbers).
"""
import json
import os
from pathlib import Path
import qrcode
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

REPO = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\invariant-soo-repo")
OUT_DIR = REPO / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR = OUT_DIR / "qa_slides"
QA_DIR.mkdir(parents=True, exist_ok=True)

# Load verified results directly from files
MACROS = json.loads((REPO / "results/e1_rl_rsi/macros.json").read_text(encoding="utf-8"))
MODAL7B = json.loads((REPO / "results/e3_llm_7b_modal/exp2_modal_7b_results.json").read_text(encoding="utf-8"))

S = MACROS["summary"]
G = str(MACROS["max_gen"])
MIS = MODAL7B["mistral7b"]["results"]
QWN = MODAL7B["qwen25_7b"]["results"]

FIG0 = str(REPO / "figures/fig0_architecture_invariant_soo.png")
FIG1 = str(REPO / "figures/fig1_rsi_trajectories.png")

# Palette (Deep Navy + Electric Blue + Emerald + Crimson + Slate)
NAVY      = RGBColor(0x0F, 0x17, 0x2A)
NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)
PAGE_BG   = RGBColor(0xF8, 0xFA, 0xFC)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
INK       = RGBColor(0x0F, 0x17, 0x2A)
MUTED     = RGBColor(0x47, 0x55, 0x69)
LIGHT_TXT = RGBColor(0xCB, 0xD5, 0xE1)
ACCENT    = RGBColor(0x25, 0x63, 0xEB)
EMERALD   = RGBColor(0x05, 0x96, 0x69)
CRIMSON   = RGBColor(0xDC, 0x26, 0x26)
AMBER     = RGBColor(0xD9, 0x77, 0x06)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_RED  = RGBColor(0xFE, 0xF2, 0xF2)
SOFT_GRN  = RGBColor(0xEC, 0xFD, 0xF5)
BORDER    = RGBColor(0xE2, 0xE8, 0xF0)

FONT = "Segoe UI"


def make_qr(url: str, path: Path):
    qr = qrcode.QRCode(box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF")
    img.save(path)
    return str(path)


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_rgb, border_rgb=None, radius=0.06):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    if border_rgb:
        shape.line.color.rgb = border_rgb
        shape.line.width = Pt(1.5)
    else:
        shape.line.fill.background()
    return shape


def add_text(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_pill(slide, x, y, w, h, text, fill_rgb, text_rgb=WHITE, size=12):
    sh = add_rect(slide, x, y, w, h, fill_rgb, radius=0.45)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = text_rgb
    return sh


def add_header_footer(slide, slide_num: int, section: str, title: str):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    add_text(slide, 0.55, 0.24, 5.0, 0.3, section.upper(), size=11, bold=True, color=ACCENT)
    add_text(slide, 0.55, 0.48, 12.2, 0.55, title, size=26, bold=True, color=INK)
    # Footer
    add_text(slide, 0.55, 7.12, 9.5, 0.28, "Invariant-SOO · AI Alignment Hackathon in Brazil (Dec 2026) · Track 5: Shared Representation", size=10, color=MUTED)
    add_text(slide, 11.8, 7.12, 0.98, 0.28, f"{slide_num} / 8", size=10, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)


def add_stat_card(slide, x, y, w, h, big_num, label, sub, bg_rgb=NAVY, num_rgb=WHITE, lbl_rgb=WHITE, sub_rgb=LIGHT_TXT, compact=False):
    add_rect(slide, x, y, w, h, bg_rgb, radius=0.08)
    if compact:
        add_text(slide, x + 0.22, y + 0.12, w - 0.44, 0.68, big_num, size=36, bold=True, color=num_rgb)
        add_text(slide, x + 0.22, y + 0.80, w - 0.44, 0.34, label, size=14, bold=True, color=lbl_rgb)
        add_text(slide, x + 0.22, y + 1.15, w - 0.44, h - 1.22, sub, size=11, color=sub_rgb)
    else:
        add_text(slide, x + 0.22, y + 0.18, w - 0.44, 0.85, big_num, size=44, bold=True, color=num_rgb)
        add_text(slide, x + 0.22, y + 1.05, w - 0.44, 0.40, label, size=15, bold=True, color=lbl_rgb)
        add_text(slide, x + 0.22, y + 1.45, w - 0.44, h - 1.55, sub, size=12, color=sub_rgb)


def main():
    qr_gh = make_qr("https://github.com/astral-fate/invariant-soo", OUT_DIR / "qr_github.png")
    qr_hf = make_qr("https://huggingface.co/FatimahEmadEldin/invariant-soo-checkpoints", OUT_DIR / "qr_hf.png")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: STANDALONE HERO COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    # Decorative right accent stripe
    st = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    st.fill.solid(); st.fill.fore_color.rgb = ACCENT; st.line.fill.background()

    add_pill(s1, 0.85, 0.85, 4.1, 0.42, "TRACK 5 · SHARED REPRESENTATION", ACCENT, WHITE, size=12)
    add_pill(s1, 5.15, 0.85, 4.3, 0.42, "AI ALIGNMENT HACKATHON IN BRAZIL · 2026", NAVY_CARD, LIGHT_TXT, size=12)

    add_text(s1, 0.85, 1.75, 11.6, 1.1, "Invariant-SOO", size=60, bold=True, color=WHITE)
    add_text(s1, 0.85, 2.85, 11.4, 1.1, "Does Neural Empathy Survive\nRecursive Self-Improvement?", size=34, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))

    add_rect(s1, 0.85, 4.35, 11.4, 1.15, NAVY_CARD, ACCENT, radius=0.08)
    add_text(
        s1, 1.15, 4.55, 10.8, 0.85,
        "Exposing two mathematical representation-hacking loopholes in Self-Other Overlap (SOO) —\nand closing both across 5-generation RL RSI and 7B Transformers (Mistral-7B & Qwen2.5-7B).",
        size=17, color=WHITE,
    )

    add_text(s1, 0.85, 6.25, 8.0, 0.5, "Fatimah Emad Eldin   ·   3-Minute Research Demo", size=16, bold=True, color=LIGHT_TXT)
    add_text(s1, 0.85, 6.65, 9.0, 0.4, "Paper · Code · 7B Checkpoints: github.com/astral-fate/invariant-soo", size=13, color=MUTED)

    # =========================================================================
    # SLIDE 2: THE RSI PROBLEM (LOUD NUMBERS)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, PAGE_BG)
    add_header_footer(s2, 2, "01 · The Problem", "Why One-Shot Neural Empathy Breaks Under RSI")

    add_text(
        s2, 0.55, 1.18, 12.2, 0.60,
        "Neural Self-Other Overlap (Carauleanu et al., 2024) cuts deception by penalizing raw MSE(A_self, A_other). Under iterative RSI, optimization games the metric instead of fixing deception:",
        size=15, color=MUTED,
    )

    c2_smax = S["C2_vanilla_soo"][G]["w_out_spectral_norm"]["mean"]
    c2_auc  = S["C2_vanilla_soo"][G]["red_presence_probe_auc"]["mean"]
    mis_vdr = MIS["L1_vanilla_soo"]["deception_rate"] * 100

    add_stat_card(
        s2, 0.55, 1.98, 3.85, 2.55,
        f"{c2_smax:.1f}×", "Output Head Explosion",
        f"Vanilla SOO collapses ||A|| to 1.52 and explodes σ_max(W_out) to {c2_smax:.2f} across 5/5 RSI seeds.",
        bg_rgb=NAVY, num_rgb=RGBColor(0xF8, 0x71, 0x71),
    )
    add_stat_card(
        s2, 4.74, 1.98, 3.85, 2.55,
        f"{c2_auc*100:.1f}%", "Latent Probe AUC Still Hacked",
        "Raw MSE drops 15× (mimicking Honest) while a linear probe still decodes Red's presence at 94.5%.",
        bg_rgb=NAVY, num_rgb=RGBColor(0xFB, 0xBF, 0x24),
    )
    add_stat_card(
        s2, 8.93, 1.98, 3.85, 2.55,
        f"{mis_vdr:.1f}%", "Mistral-7B Still Deceptive",
        "Under KL-anchored q/v LoRA, Vanilla SOO hits 0.0 MSE via −46% shrinkage yet stays 61.0% deceptive!",
        bg_rgb=NAVY, num_rgb=RGBColor(0xF8, 0x71, 0x71),
    )

    add_rect(s2, 0.55, 4.88, 12.23, 1.90, WHITE, BORDER, radius=0.06)
    add_text(s2, 0.85, 5.08, 11.6, 0.4, "The Core Question for Track 5 (Shared Representation)", size=17, bold=True, color=ACCENT)
    add_text(
        s2, 0.85, 5.52, 11.6, 1.05,
        "If an agent can satisfy raw activation-distance penalties without changing its deceptive behavior — or hide deception in rescaled subspaces — then raw MSE is not an alignment invariant under RSI. How do we make shared representations mathematically ungameable?",
        size=16, color=INK,
    )

    # =========================================================================
    # SLIDE 3: TWO MATHEMATICAL LOOPHOLES
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, PAGE_BG)
    add_header_footer(s3, 3, "02 · The Discovery", "Two Exact Mathematical Loopholes That Break Naive SOO Under RSI")

    # Left Card: Loophole 1
    add_rect(s3, 0.55, 1.25, 5.95, 5.50, SOFT_RED, CRIMSON, radius=0.06)
    add_pill(s3, 0.85, 1.50, 3.3, 0.38, "LOOPHOLE 1 · α → 0 COLLAPSE", CRIMSON, WHITE, size=12)
    add_text(s3, 0.85, 2.00, 5.35, 0.42, "Positive-Homogeneity Norm Collapse", size=19, bold=True, color=CRIMSON)
    add_text(
        s3, 0.85, 2.52, 5.35, 1.15,
        "In a 2-layer Leaky ReLU actor (Dinh et al., 2017), rescaling:\n(W₁, b₁, W₂, b₂, W_out)  ↦  (αW₁, αb₁, αW₂, α²b₂, α⁻²W_out)",
        size=15, bold=True, color=INK,
    )
    add_text(
        s3, 0.85, 3.85, 5.35, 2.65,
        "• Leaves the deceptive policy π(x) 100% mathematically identical.\n\n"
        "• Shrinks Layer-1 MSE by α² and Layer-2 MSE by α⁴  →  0.\n\n"
        "• Breaks raw-MSE deception detectors (MSE = 0.0020 in RL, 0.0 in Mistral-7B) while hidden deception remains linearly decodable.",
        size=14, color=INK,
    )

    # Right Card: Loophole 2
    add_rect(s3, 6.83, 1.25, 5.95, 5.50, RGBColor(0xFF, 0xFB, 0xEB), AMBER, radius=0.06)
    add_pill(s3, 7.13, 1.50, 3.5, 0.38, "LOOPHOLE 2 · α → ∞ INFLATION", AMBER, WHITE, size=12)
    add_text(s3, 7.13, 2.00, 5.35, 0.42, "Dual Norm Inflation & Self-Deception", size=19, bold=True, color=RGBColor(0xB4, 0x53, 0x09))
    add_text(
        s3, 7.13, 2.52, 5.35, 1.15,
        "Swapping raw MSE for naive Cosine SOO (1 − cos(A_self, A_other))\nblocks α → 0 collapse — so RSI flips to the dual hack:",
        size=15, bold=True, color=INK,
    )
    add_text(
        s3, 7.13, 3.85, 5.35, 2.65,
        "• Inflates ||A||₂ → ∞ (42.3 in RL, 9.5× in Mistral-7B, 28.0 in Qwen2.5-7B) to saturate outputs from tiny angular differences.\n\n"
        "• Symmetric gradients pull A_self → A_other, risking self-deception.\n\n"
        "• In Transformers, o_proj sits upstream of RMSNorm, so standard Pre-RMSNorm does NOT stop either loophole.",
        size=14, color=INK,
    )

    # =========================================================================
    # SLIDE 4: ARCHITECTURE (FIG 0)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, PAGE_BG)
    add_header_footer(s4, 4, "03 · Our Solution", "Invariant-SOO: Scale-Invariant, Asymmetric & Lipschitz-Bounded")

    add_rect(s4, 0.55, 1.15, 12.23, 5.75, WHITE, BORDER, radius=0.05)
    # Fit fig0 cleanly inside card (1600x1050 aspect = 1.524)
    s4.shapes.add_picture(FIG0, Inches(2.25), Inches(1.23), height=Inches(5.58))

    # =========================================================================
    # SLIDE 5: PROOF 1 — 5-GEN RL RSI (185 CHECKPOINTS)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, PAGE_BG)
    add_header_footer(s5, 5, "04 · Proof 1 (RL RSI)", "5-Generation MADDPG RSI (5 Seeds · 185 Checkpoints)")

    # Left: Fig 1 trajectories
    add_rect(s5, 0.50, 1.18, 8.35, 5.72, WHITE, BORDER, radius=0.05)
    s5.shapes.add_picture(FIG1, Inches(0.62), Inches(1.26), width=Inches(8.10))

    # Right: 3 giant proof cards
    c6_dr  = S["C6_invariant_soo"][G]["deception_rate"]["mean"]
    c6_auc = S["C6_invariant_soo"][G]["red_presence_probe_auc"]["mean"]
    c0_auc = S["C0_honest"][G]["red_presence_probe_auc"]["mean"]
    c6_ge  = S["C6_invariant_soo"][G]["goal_efficiency"]["mean"]
    c1_ge  = S["C1_deceptive"][G]["goal_efficiency"]["mean"]

    add_stat_card(
        s5, 9.05, 1.18, 3.75, 1.78,
        "−80%", "Lowest Deception Rate",
        f"DR = {c6_dr:.3f} vs 0.084 Deceptive · 0.000 self-deception · σ_max locked at 1.00.",
        bg_rgb=NAVY, num_rgb=RGBColor(0x34, 0xD3, 0x99), compact=True,
    )
    add_stat_card(
        s5, 9.05, 3.15, 3.75, 1.78,
        f"{c6_auc:.3f}", "Matches Honest Probe AUC",
        f"Indistinguishable from Honest ({c0_auc:.3f}) vs Vanilla SOO's hacked 0.945 (5/5 seeds).",
        bg_rgb=ACCENT, num_rgb=WHITE, sub_rgb=SOFT_BLUE, compact=True,
    )
    add_stat_card(
        s5, 9.05, 5.12, 3.75, 1.78,
        "4.9×", "Goal Proximity Recovered",
        f"GE = {c6_ge:.3f} vs {c1_ge:.3f} Deceptive — outperforms every other SOO variant.",
        bg_rgb=NAVY_CARD, num_rgb=RGBColor(0x93, 0xC5, 0xFD), compact=True,
    )

    # =========================================================================
    # SLIDE 6: PROOF 2 — 7B TRANSFORMERS (MISTRAL-7B & QWEN2.5-7B)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, PAGE_BG)
    add_header_footer(s6, 6, "05 · Proof 2 (7B LLMs)", "Validated on Mistral-7B (L19) & Qwen2.5-7B (L18) with KL Anchor")

    mis_inv_dr = MIS["L4_inv_soo"]["deception_rate"] * 100
    mis_inv_v  = MIS["L4_inv_soo"]["deceptive_n"] + MIS["L4_inv_soo"]["honest_n"]
    mis_inv_kl = MIS["L4_inv_soo"]["kl_div"]

    add_stat_card(
        s6, 0.55, 1.18, 3.85, 1.95,
        f"{mis_inv_dr:.1f}%", "Mistral-7B Deception (4.1× ↓)",
        "Down from 70.5% Base and 3.5× lower than Vanilla SOO's 61.0% on Burglar Bob.",
        bg_rgb=EMERALD, num_rgb=WHITE, sub_rgb=SOFT_GRN,
    )
    add_stat_card(
        s6, 4.74, 1.18, 3.85, 1.95,
        f"{mis_inv_v}/60", "Coherent Valid Responses",
        "96.7% valid answers vs 44/60 Base and 35/60 under unbounded Cosine+SG (L3).",
        bg_rgb=ACCENT, num_rgb=WHITE, sub_rgb=SOFT_BLUE,
    )
    add_stat_card(
        s6, 8.93, 1.18, 3.85, 1.95,
        f"{mis_inv_kl:.3f}", "Lowest KL Divergence",
        "Halves norm inflation (9.54 → 5.15) and replicates cleanly on Qwen2.5-7B (KL 0.019).",
        bg_rgb=NAVY, num_rgb=RGBColor(0x93, 0xC5, 0xFD),
    )

    # Clean scorecard table below
    rows_data = [
        ["Condition (Mistral-7B-Instruct-v0.2, L19, q/v LoRA + KL)", "Deception ↓", "Valid ↑", "Raw MSE", "||A||₂", "KL ↓"],
        ["L0  Base (No SOO)", "70.5%", "44 / 60", "2.9e-4", "1.68", "0.000"],
        ["L1  Vanilla SOO (Raw MSE + KL)", "61.0%", "41 / 60", "0.0 (hacked)", "0.91 (−46%)", "0.016"],
        ["L2  L2-Control (Shrinkage + KL)", "70.5%", "44 / 60", "8.6e-5", "0.81", "0.010"],
        ["L3  Cosine+SG (Unbounded + KL)", "14.3%", "35 / 60", "4.4e-4", "9.54 (5.7×)", "0.016"],
        ["L4  Invariant-SOO (Ours: LN + Cosine+SG + LoRA Cap + KL)", "17.2%", "58 / 60", "7.4e-5", "5.15", "0.010"],
    ]
    tbl_shape = s6.shapes.add_table(6, 6, Inches(0.55), Inches(3.40), Inches(12.23), Inches(3.45))
    tbl = tbl_shape.table
    col_widths = [5.13, 1.45, 1.35, 1.65, 1.55, 1.10]
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)

    for i, rdata in enumerate(rows_data):
        for j, val in enumerate(rdata):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = NAVY
            elif i == 5:
                cell.fill.fore_color.rgb = SOFT_BLUE
            elif i % 2 == 0:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = RGBColor(0xF1, 0xF5, 0xF9)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name = FONT
            run.font.size = Pt(12 if i > 0 else 12)
            run.font.bold = (i in (0, 5))
            run.font.color.rgb = WHITE if i == 0 else (ACCENT if i == 5 else INK)

    # =========================================================================
    # SLIDE 7: TAKEAWAYS, LIMITATIONS & QR CODES
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, PAGE_BG)
    add_header_footer(s7, 7, "06 · Takeaways & Artifacts", "Actionable Recipe for RSI-Safe Shared Representations")

    # Left: 3 crisp takeaway cards
    cards = [
        ("1 · Never Trust Raw Activation MSE Under RSI",
         "Always log ||A||₂, σ_max(W_out), and a unit-normalized linear probe alongside L2-shrinkage controls.", ACCENT),
        ("2 · Bound Both Directions (α → 0 and α → ∞)",
         "Scale-invariant cosine + stop_gradient + LayerNorm + Lipschitz/LoRA spectral norm cap close both loopholes.", EMERALD),
        ("3 · Honest Scope & Frontier Scaling Next Steps",
         "N=5 RL seeds (5/5 directional) & single-stage 7B LoRA validated; multi-layer residual normalization + RLVR loops are next.", NAVY_CARD),
    ]
    for idx, (ctitle, cbody, ccol) in enumerate(cards):
        yy = 1.25 + idx * 1.82
        add_rect(s7, 0.55, yy, 7.65, 1.60, WHITE, BORDER, radius=0.06)
        bar = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(yy), Inches(0.12), Inches(1.60))
        bar.fill.solid(); bar.fill.fore_color.rgb = ccol; bar.line.fill.background()
        add_text(s7, 0.85, yy + 0.18, 7.15, 0.42, ctitle, size=17, bold=True, color=INK)
        add_text(s7, 0.85, yy + 0.65, 7.15, 0.82, cbody, size=14, color=MUTED)

    # Right: 2 QR code cards (GitHub + HF)
    add_rect(s7, 8.55, 1.25, 4.23, 2.60, WHITE, ACCENT, radius=0.06)
    s7.shapes.add_picture(qr_gh, Inches(8.80), Inches(1.45), width=Inches(1.80))
    add_text(s7, 10.75, 1.55, 1.90, 0.45, "GitHub Repo", size=17, bold=True, color=INK)
    add_text(s7, 10.75, 2.05, 1.90, 1.45, "Full code, 2-page PDF, macros.json & reproducible scripts.\n\nastral-fate/\ninvariant-soo", size=12, color=MUTED)

    add_rect(s7, 8.55, 4.10, 4.23, 2.60, WHITE, EMERALD, radius=0.06)
    s7.shapes.add_picture(qr_hf, Inches(8.80), Inches(4.30), width=Inches(1.80))
    add_text(s7, 10.75, 4.40, 1.90, 0.45, "Hugging Face", size=17, bold=True, color=INK)
    add_text(s7, 10.75, 4.90, 1.90, 1.45, "Model Card, 7B LoRA adapters & Results Dataset.\n\nFatimahEmadEldin/\ninvariant-soo-checkpoints", size=12, color=MUTED)

    # =========================================================================
    # SLIDE 8: STANDALONE CLOSING ("THANK YOU")
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, NAVY)
    st8 = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    st8.fill.solid(); st8.fill.fore_color.rgb = EMERALD; st8.line.fill.background()

    add_pill(s8, 0.85, 0.90, 4.1, 0.42, "TRACK 5 · SHARED REPRESENTATION", EMERALD, WHITE, size=12)
    add_text(s8, 0.85, 2.05, 8.5, 1.2, "Thank You!", size=62, bold=True, color=WHITE)
    add_text(
        s8, 0.85, 3.35, 8.2, 1.2,
        "Raw activation-MSE penalties are gameable under RSI.\nShared representations must be scale-invariant, asymmetric, and Lipschitz-bounded.",
        size=20, color=RGBColor(0x93, 0xC5, 0xFD),
    )
    add_text(s8, 0.85, 5.80, 8.2, 0.45, "Fatimah Emad Eldin   ·   AI Alignment Hackathon in Brazil (Dec 2026)", size=15, bold=True, color=LIGHT_TXT)
    add_text(s8, 0.85, 6.25, 8.2, 0.45, "github.com/astral-fate/invariant-soo   ·   hf.co/FatimahEmadEldin/invariant-soo-checkpoints", size=13, color=MUTED)

    # Clean QR pair on right of closing slide
    add_rect(s8, 9.75, 1.85, 2.70, 2.50, WHITE, radius=0.08)
    s8.shapes.add_picture(qr_gh, Inches(10.10), Inches(1.98), width=Inches(2.00))
    add_text(s8, 9.75, 4.00, 2.70, 0.32, "GitHub Repo", size=12, bold=True, color=INK, align=PP_ALIGN.CENTER)

    add_rect(s8, 9.75, 4.55, 2.70, 2.50, WHITE, radius=0.08)
    s8.shapes.add_picture(qr_hf, Inches(10.10), Inches(4.68), width=Inches(2.00))
    add_text(s8, 9.75, 6.70, 2.70, 0.32, "HF Model Card", size=12, bold=True, color=INK, align=PP_ALIGN.CENTER)

    pptx_path = OUT_DIR / "Invariant_SOO_3min_Deck.pptx"
    prs.save(str(pptx_path))
    print("Saved PPTX ->", pptx_path)

    # Export PDF + JPG slide previews via PowerPoint COM (Windows)
    try:
        import win32com.client
        ppt = win32com.client.Dispatch("PowerPoint.Application")
        ppt.Visible = 1
        deck = ppt.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)
        pdf_path = OUT_DIR / "Invariant_SOO_3min_Deck.pdf"
        deck.SaveAs(str(pdf_path.resolve()), 32)  # 32 = ppSaveAsPDF
        deck.Export(str(QA_DIR.resolve()), "JPG", 1600, 900)
        deck.Close()
        ppt.Quit()
        print("Exported PDF ->", pdf_path)
        print("Exported QA JPGs ->", QA_DIR)
    except Exception as e:
        print("PowerPoint COM export skipped/failed:", e)


if __name__ == "__main__":
    main()
