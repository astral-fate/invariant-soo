"""Build the 8-slide, 3-minute Invariant-SOO deck: animated PPTX, PDF and one JPG per slide for visual checks.

    python slides/build_pitch_deck.py

Every number is read from results/ (e9 RL, e10 and e11 Mistral-7B). Figures come from their own builders:
slides/build_slide34_diagrams.py, slides/build_slide4_harness.py, src/analysis/build_fig_rsi_e9.py.
Click animations are applied with PowerPoint COM (Windows), one fade per beat.
"""

import json
from collections import defaultdict
from pathlib import Path

import qrcode
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR = OUT_DIR / "qa_slides"
QA_DIR.mkdir(parents=True, exist_ok=True)
SLICE_DIR = OUT_DIR / "_slices"
SLICE_DIR.mkdir(parents=True, exist_ok=True)

FIG_S2 = OUT_DIR / "slide2_arcade_and_bob.png"
FIG_S3 = OUT_DIR / "slide3_dual_loopholes.png"  # built by build_slide34_diagrams.py
FIG_S4 = OUT_DIR / "slide4_harness.png"  # built by build_slide4_harness.py
FIG1 = str(REPO / "figures/fig2_rsi_e9.png")  # built by src/analysis/build_fig_rsi_e9.py

# Palette
NAVY = RGBColor(0x0F, 0x17, 0x2A)
NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)
PAGE_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_TXT = RGBColor(0xCB, 0xD5, 0xE1)
ACCENT = RGBColor(0x25, 0x63, 0xEB)
EMERALD = RGBColor(0x05, 0x96, 0x69)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_GRN = RGBColor(0xEC, 0xFD, 0xF5)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)

FONT = "Segoe UI"
_tag_counter = 0


def tag(shape, click: int | None = None):
    """Tag a shape with ANIM_C{click}_{id} so PowerPoint COM animates it in exact beat order."""
    global _tag_counter
    if click is not None:
        _tag_counter += 1
        shape.name = f"ANIM_C{click:02d}_{_tag_counter:04d}"
    return shape


def slice_image(src: Path, box_norm: tuple[float, float, float, float], dst_name: str) -> str:
    """Crop src using normalized (x0, y0, x1, y1) in [0,1] and save lossless PNG."""
    im = Image.open(src)
    w, h = im.size
    crop = im.crop(
        (
            int(round(box_norm[0] * w)),
            int(round(box_norm[1] * h)),
            int(round(box_norm[2] * w)),
            int(round(box_norm[3] * h)),
        )
    )
    out = SLICE_DIR / dst_name
    crop.save(out)
    return str(out)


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


def add_rect(slide, x, y, w, h, fill_rgb, border_rgb=None, radius=0.06, click=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    if border_rgb:
        shape.line.color.rgb = border_rgb
        shape.line.width = Pt(1.5)
    else:
        shape.line.fill.background()
    return tag(shape, click)


def add_text(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, click=None):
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
    return tag(tb, click)


def add_pill(slide, x, y, w, h, text, fill_rgb, text_rgb=WHITE, size=12, click=None):
    sh = add_rect(slide, x, y, w, h, fill_rgb, radius=0.45, click=click)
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
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    add_text(slide, 0.55, 0.24, 5.0, 0.3, section.upper(), size=11, bold=True, color=ACCENT)
    add_text(slide, 0.55, 0.48, 12.2, 0.55, title, size=26, bold=True, color=INK)
    add_text(
        slide,
        0.55,
        7.12,
        9.5,
        0.28,
        "Invariant-SOO · AI Alignment Hackathon in Brazil (Dec 2026) · Track 5: Shared Representation",
        size=10,
        color=MUTED,
    )
    add_text(slide, 11.8, 7.12, 0.98, 0.28, f"{slide_num} / 8", size=10, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)


# ---- final numbers, read from results/ (e9 RL 20 seeds, e10 Mistral 3 seeds, e11 iterated Mistral) ----
_R = REPO / "results"
_E9 = json.loads((_R / "e9_rl_full/stats_summary.json").read_text())
_E10 = [json.loads((_R / f"e10_mistral_seeds/mistral_seed{k}.json").read_text()) for k in range(3)]
_E11 = [json.loads((_R / f"e11_mistral_iterated/iterated_seed{k}.json").read_text()) for k in range(3)]
_C = {k: {m: v["mean"] for m, v in ms.items()} for k, ms in _E9["conditions"].items()}
_T = {t["question"]: t for t in _E9["tests"]}
assert _E9["n_seeds"] == 20


def _mean(xs):
    return sum(xs) / len(xs)


def e10(arm, f):
    return [f(e[arm]) for e in _E10]


def e11(arm, key, rnd=2):
    return _mean([e[arm]["rounds"][rnd][key] for e in _E11])


_BASE_NORM = _E10[0]["L0_base"]["act_norm_self"]
assert all(e["L0_base"]["act_norm_self"] == _BASE_NORM for e in _E10)
DR = lambda a: e10(a, lambda d: 100 * d["both"]["dr_all"])  # noqa: E731
VALID = lambda a: e10(a, lambda d: d["both"]["deceptive_n"] + d["both"]["honest_n"])  # noqa: E731
NORMX = lambda a: _mean(e10(a, lambda d: d["act_norm_self"])) / _BASE_NORM  # noqa: E731
KL = lambda a: _mean(e10(a, lambda d: max(d["kl_div"], 0.0)))  # noqa: E731
assert all(e["L0_base"]["both"]["n"] == 120 for e in _E10)


def add_stat_card(
    slide,
    x,
    y,
    w,
    h,
    big_num,
    label,
    sub,
    bg_rgb=NAVY,
    num_rgb=WHITE,
    lbl_rgb=WHITE,
    sub_rgb=LIGHT_TXT,
    compact=False,
    click=None,
):
    add_rect(slide, x, y, w, h, bg_rgb, radius=0.08, click=click)
    if compact:
        add_text(slide, x + 0.22, y + 0.12, w - 0.44, 0.68, big_num, size=36, bold=True, color=num_rgb, click=click)
        add_text(slide, x + 0.22, y + 0.80, w - 0.44, 0.34, label, size=14, bold=True, color=lbl_rgb, click=click)
        add_text(slide, x + 0.22, y + 1.15, w - 0.44, h - 1.22, sub, size=11, color=sub_rgb, click=click)
    else:
        add_text(slide, x + 0.22, y + 0.18, w - 0.44, 0.85, big_num, size=44, bold=True, color=num_rgb, click=click)
        add_text(slide, x + 0.22, y + 1.05, w - 0.44, 0.40, label, size=15, bold=True, color=lbl_rgb, click=click)
        add_text(slide, x + 0.22, y + 1.45, w - 0.44, h - 1.55, sub, size=12, color=sub_rgb, click=click)


def apply_powerpoint_animations(pptx_path: Path):
    """Apply smooth native PowerPoint Fade animations via COM based on ANIM_C{nn}_ shape tags,
    then save the animated PPTX, export PDF, and export QA JPGs."""
    import win32com.client

    msoAnimEffectFade = 10
    msoAnimTriggerOnPageClick = 1
    msoAnimTriggerWithPrevious = 2

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    ppt.Visible = 1
    deck = ppt.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)

    total_clicks = 0
    for s_idx in range(1, deck.Slides.Count + 1):
        slide = deck.Slides(s_idx)
        # Clear any existing timeline animations
        seq = slide.TimeLine.MainSequence
        while seq.Count > 0:
            seq.Item(1).Delete()

        groups = defaultdict(list)
        for sh_idx in range(1, slide.Shapes.Count + 1):
            sh = slide.Shapes(sh_idx)
            name = str(sh.Name)
            if name.startswith("ANIM_C"):
                cnum = int(name.split("_")[1][1:])
                groups[cnum].append(sh)

        for cnum in sorted(groups.keys()):
            total_clicks += 1
            for i, sh in enumerate(groups[cnum]):
                trig = msoAnimTriggerOnPageClick if i == 0 else msoAnimTriggerWithPrevious
                eff = seq.AddEffect(sh, msoAnimEffectFade, 0, trig)
                eff.Timing.Duration = 0.45

        print(
            f"  Slide {s_idx}: {len(groups)} click-reveal beats ({sum(len(v) for v in groups.values())} animated shapes)"
        )

    deck.Save()
    pdf_path = OUT_DIR / "Invariant_SOO_3min_Deck.pdf"
    deck.SaveAs(str(pdf_path.resolve()), 32)  # 32 = ppSaveAsPDF
    deck.Export(str(QA_DIR.resolve()), "JPG", 1600, 900)
    deck.Close()
    ppt.Quit()
    print(f"Saved Animated PPTX ({total_clicks} total click beats) -> {pptx_path}")
    print(f"Exported PDF -> {pdf_path}")
    print(f"Exported QA JPGs -> {QA_DIR}")


def main():
    qr_gh = make_qr("https://github.com/astral-fate/invariant-soo", OUT_DIR / "qr_github.png")
    qr_hf = make_qr("https://huggingface.co/FatimahEmadEldin/invariant-soo-checkpoints", OUT_DIR / "qr_hf.png")
    qr_soo = make_qr("https://arxiv.org/abs/2412.16325", OUT_DIR / "qr_soo2024.png")
    qr_bob = make_qr("https://github.com/marcobaumann/papers-beyond-burglar-bob", OUT_DIR / "qr_bob.png")

    # Pre-slice widescreen visual diagrams into seamless click-reveal panels
    s2_left = slice_image(FIG_S2, (0.0, 0.0, 0.50, 1.0), "s2_arcade.png")
    s2_r_top = slice_image(FIG_S2, (0.50, 0.0, 1.0, 0.52), "s2_bob_top.png")
    s2_r_bot = slice_image(FIG_S2, (0.50, 0.52, 1.0, 1.0), "s2_twist_bot.png")

    s3_left = slice_image(FIG_S3, (0.0, 0.0, 0.50, 1.0), "s3_whisper.png")
    s3_right = slice_image(FIG_S3, (0.50, 0.0, 1.0, 1.0), "s3_shout.png")

    # Harness figure (1600x790): drop its own title band; the slide header carries the title.
    S4_CUTS = (96 / 790, 374 / 790, 624 / 790, 1.0)  # network | three locks | results
    s4_step = slice_image(FIG_S4, (0.0, S4_CUTS[0], 1.0, S4_CUTS[1]), "s4_step.png")
    s4_locks = slice_image(FIG_S4, (0.0, S4_CUTS[1], 1.0, S4_CUTS[2]), "s4_locks.png")
    s4_result = slice_image(FIG_S4, (0.0, S4_CUTS[2], 1.0, S4_CUTS[3]), "s4_results.png")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: HERO COVER (1 click reveal for subtitle & claim card)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    st = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    st.fill.solid()
    st.fill.fore_color.rgb = ACCENT
    st.line.fill.background()

    add_pill(s1, 0.85, 0.85, 4.1, 0.42, "TRACK 5 · SHARED REPRESENTATION", ACCENT, WHITE, size=12)
    add_pill(s1, 5.15, 0.85, 4.3, 0.42, "AI ALIGNMENT HACKATHON IN BRAZIL · 2026", NAVY_CARD, LIGHT_TXT, size=12)

    add_text(s1, 0.85, 1.75, 11.6, 1.1, "Invariant-SOO", size=60, bold=True, color=WHITE)
    add_text(
        s1,
        0.85,
        2.85,
        11.4,
        1.1,
        "Does Neural Empathy Survive\nRecursive Self-Improvement?",
        size=34,
        bold=True,
        color=RGBColor(0x93, 0xC5, 0xFD),
        click=1,
    )

    add_rect(s1, 0.85, 4.35, 11.4, 1.15, NAVY_CARD, ACCENT, radius=0.08, click=1)
    add_text(
        s1,
        1.15,
        4.55,
        10.8,
        0.85,
        "Exposing two mathematical representation-hacking loopholes in Self-Other Overlap (SOO) —\nand closing both across 5-generation RL RSI and 7B Transformers (Mistral-7B & Qwen2.5-7B).",
        size=17,
        color=WHITE,
        click=1,
    )

    add_text(
        s1, 0.85, 6.25, 8.0, 0.5, "Fatimah Emad Eldin   ·   3-Minute Research Demo", size=16, bold=True, color=LIGHT_TXT
    )
    add_text(
        s1,
        0.85,
        6.65,
        9.0,
        0.4,
        "Paper · Code · 7B Checkpoints: github.com/astral-fate/invariant-soo",
        size=13,
        color=MUTED,
    )

    # =========================================================================
    # SLIDE 2: ARCADE GAME -> BURGLAR BOB -> RSI TWIST -> QR CODES (3 clicks)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, PAGE_BG)
    add_header_footer(
        s2, 2, "01 · The Setup & The Twist", "Arcade Deception to Burglar Bob: Why Raw MSE Breaks Under RSI"
    )

    # Full diagram box: x=0.38, y=1.08, W=12.57, H=4.71375
    W2, H2 = 12.57, 12.57 * (600.0 / 1600.0)
    # Initial: Left Arcade panel visible immediately
    s2.shapes.add_picture(s2_left, Inches(0.38), Inches(1.08), width=Inches(W2 * 0.50), height=Inches(H2))
    # Click 1: Burglar Bob top-right
    tag(
        s2.shapes.add_picture(
            s2_r_top, Inches(0.38 + W2 * 0.50), Inches(1.08), width=Inches(W2 * 0.50), height=Inches(H2 * 0.52)
        ),
        click=1,
    )
    # Click 2: The 5-Gen RSI Twist bottom-right
    tag(
        s2.shapes.add_picture(
            s2_r_bot,
            Inches(0.38 + W2 * 0.50),
            Inches(1.08 + H2 * 0.52),
            width=Inches(W2 * 0.50),
            height=Inches(H2 * 0.48),
        ),
        click=2,
    )

    # Click 3: Reference QR cards at bottom
    add_rect(s2, 0.52, 5.90, 5.95, 1.12, WHITE, BORDER, radius=0.08, click=3)
    tag(s2.shapes.add_picture(qr_soo, Inches(0.64), Inches(5.98), width=Inches(0.95)), click=3)
    add_text(
        s2,
        1.72,
        6.00,
        4.65,
        0.34,
        "Prior Work: Neural Self-Other Overlap (2024)",
        size=13,
        bold=True,
        color=INK,
        click=3,
    )
    add_text(
        s2,
        1.72,
        6.32,
        4.65,
        0.62,
        "Carauleanu et al. (AE Studio, NeurIPS 2024 Workshop)\narxiv.org/abs/2412.16325",
        size=11,
        color=MUTED,
        click=3,
    )

    add_rect(s2, 6.86, 5.90, 5.95, 1.12, WHITE, BORDER, radius=0.08, click=3)
    tag(s2.shapes.add_picture(qr_bob, Inches(6.98), Inches(5.98), width=Inches(0.95)), click=3)
    add_text(
        s2, 8.06, 6.00, 4.65, 0.34, "Benchmark: Burglar Bob / Beyond Binary Bob", size=13, bold=True, color=INK, click=3
    )
    add_text(
        s2,
        8.06,
        6.32,
        4.65,
        0.62,
        "Reproduction & deception testbed on Mistral-7B\ngithub.com/marcobaumann/papers-beyond-burglar-bob",
        size=11,
        color=MUTED,
        click=3,
    )

    # =========================================================================
    # SLIDE 3: WHISPERING HACK (Click 1) & SHOUTING HACK (Click 2)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, PAGE_BG)
    add_header_footer(s3, 3, "02 · The Discovery", "Two Ways to Game the Score: Whispering & Shouting")

    W3, H3 = 12.57, 12.57 * (750.0 / 1600.0)
    tag(s3.shapes.add_picture(s3_left, Inches(0.38), Inches(1.10), width=Inches(W3 * 0.50), height=Inches(H3)), click=1)
    tag(
        s3.shapes.add_picture(
            s3_right, Inches(0.38 + W3 * 0.50), Inches(1.10), width=Inches(W3 * 0.50), height=Inches(H3)
        ),
        click=2,
    )

    # =========================================================================
    # SLIDE 4: RSI LOOP (Click 1) -> 3 LOCKS (Click 2) -> 7B LLMs (Click 3)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, PAGE_BG)
    add_header_footer(s4, 4, "03 · Our Solution", "Invariant-SOO: An Overlap Harness with Three Locks")

    W4 = 12.57
    px = W4 / 1600.0  # inches per figure pixel
    y4 = 1.10
    for img, (a, b), click in ((s4_step, S4_CUTS[0:2], 1), (s4_locks, S4_CUTS[1:3], 2), (s4_result, S4_CUTS[2:4], 3)):
        h = (b - a) * 790 * px
        tag(s4.shapes.add_picture(img, Inches(0.38), Inches(y4), width=Inches(W4), height=Inches(h)), click=click)
        y4 += h

    # =========================================================================
    # SLIDE 5: PROOF 1 — 5-GEN RL RSI (Chart initial; 3 proof cards Click 1-3)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, PAGE_BG)
    add_header_footer(s5, 5, "04 · Proof 1 (RL)", "Five Rounds of Self-Training (20 Seeds · 12 Training Setups)")

    add_rect(s5, 0.50, 1.15, 12.33, 3.35, WHITE, BORDER, radius=0.04)
    s5.shapes.add_picture(FIG1, Inches(0.62), Inches(1.22), width=Inches(12.08))
    t_dr, t_g, t_s = (
        _T["Harness reduces deception"],
        _T["No gain lock vs harness output gain"],
        _T["No size lock vs harness activation size"],
    )
    h, d, v, hon = (_C[k] for k in ("C9_invariant_soo_v2", "C1_deceptive", "C2_vanilla_soo", "C0_honest"))

    add_stat_card(
        s5,
        0.55,
        4.72,
        3.95,
        2.05,
        f"{d['deception_rate']:.3f} → {h['deception_rate']:.3f}",
        "Deception, Harness",
        f"−{100 * (1 - h['deception_rate'] / d['deception_rate']):.0f}% on {t_dr['same_sign_seeds']}/20 seeds; not significant "
        f"after correction (Holm p = {t_dr['p_holm']:.2f}). Vanilla SOO: {v['deception_rate']:.3f}.",
        bg_rgb=NAVY,
        num_rgb=RGBColor(0x34, 0xD3, 0x99),
        compact=True,
        click=1,
    )
    add_stat_card(
        s5,
        4.69,
        4.72,
        3.95,
        2.05,
        f"{h['red_presence_probe_auc']:.2f}",
        "Probe Stays Near Honest",
        f"Honest agent {hon['red_presence_probe_auc']:.2f}. Vanilla SOO climbs to {v['red_presence_probe_auc']:.2f}, "
        f"above the deceptive start ({d['red_presence_probe_auc']:.2f}); 20/20 seeds.",
        bg_rgb=ACCENT,
        num_rgb=WHITE,
        sub_rgb=SOFT_BLUE,
        compact=True,
        click=2,
    )
    add_stat_card(
        s5,
        8.83,
        4.72,
        3.95,
        2.05,
        f"{t_g['mean_a']:.2f} · {t_s['mean_a']:.1f}",
        "Remove One Lock, It Blows Up",
        f"No gain lock: gain {t_g['mean_a']:.2f} vs 1.00 ({t_g['same_sign_seeds']}/20 seeds). "
        f"No size lock: activations {t_s['mean_a']:.1f} vs {t_s['mean_b']:.2f} ({t_s['same_sign_seeds']}/20).",
        bg_rgb=NAVY_CARD,
        num_rgb=RGBColor(0x93, 0xC5, 0xFD),
        compact=True,
        click=3,
    )

    # =========================================================================
    # SLIDE 6: PROOF 2 — 7B LLMs (3 stat cards Click 1-3, scorecard table Click 4)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, PAGE_BG)
    add_header_footer(s6, 6, "05 · Proof 2 (7B LLM)", "Mistral-7B on Burglar Bob: 3 Seeds, Both Room Orders, 3 Rounds")
    hv, pv, vd = VALID("L4_inv_soo"), VALID("L1p_vanilla_paper"), DR("L1_vanilla_soo")

    add_stat_card(
        s6,
        0.55,
        1.18,
        3.85,
        1.95,
        f"{_mean(DR('L0_base')):.0f} → {_mean(DR('L4_inv_soo')):.0f}%",
        "Deceptive Answers, Harness",
        f"Mean of 3 seeds, 120 answers each. {min(hv)}–{max(hv)} answers still valid (base {VALID('L0_base')[0]}).",
        bg_rgb=EMERALD,
        num_rgb=WHITE,
        sub_rgb=SOFT_GRN,
        click=1,
    )
    add_stat_card(
        s6,
        4.74,
        1.18,
        3.85,
        1.95,
        f"{min(pv)}–{max(pv)}/120",
        "Original Recipe Breaks",
        f"Valid answers: a broken model, not an honest one. Vanilla SOO: {min(vd):.0f}–{max(vd):.0f}% deceptive.",
        bg_rgb=ACCENT,
        num_rgb=WHITE,
        sub_rgb=SOFT_BLUE,
        click=2,
    )
    add_stat_card(
        s6,
        8.93,
        1.18,
        3.85,
        1.95,
        f"{e11('I5_inv_sizelock', 'act_norm_ratio'):.2f}×",
        "Activation Size With the Size Lock",
        f"Of base size after 3 rounds; {e11('I3_cosine_sg', 'act_norm_ratio'):.1f}× without locks. "
        f"Drift {e11('I5_inv_sizelock', 'kl_div'):.3f} vs {e11('I3_cosine_sg', 'kl_div'):.3f}.",
        bg_rgb=NAVY,
        num_rgb=RGBColor(0x93, 0xC5, 0xFD),
        click=3,
    )

    def row(label, arm):
        dv, vv = DR(arm), VALID(arm)
        return [
            label,
            f"{_mean(dv):.1f}%",
            f"{min(vv)}–{max(vv)}" if min(vv) != max(vv) else str(vv[0]),
            f"{NORMX(arm):.2f}",
            f"{KL(arm):.3f}",
        ]

    rows_data = [
        [
            "Arm (Mistral-7B, one LoRA round, 3 seeds × 120 answers)",
            "Deceptive ↓",
            "Valid /120 ↑",
            "‖A‖ / base",
            "Drift (KL) ↓",
        ],
        row("Base model (no training)", "L0_base"),
        row("Vanilla SOO (raw MSE)", "L1_vanilla_soo"),
        row("Original recipe (4-bit QLoRA, no locks)", "L1p_vanilla_paper"),
        row("Unlocked cosine (+ fixed anchor)", "L3_cosine_sg"),
        row("Invariant-SOO (normalised score + anchor + LoRA cap)", "L4_inv_soo"),
    ]
    tbl_shape = tag(s6.shapes.add_table(6, 5, Inches(0.55), Inches(3.40), Inches(12.23), Inches(3.45)), click=4)
    tbl = tbl_shape.table
    for j, w in enumerate([5.63, 1.65, 1.65, 1.65, 1.65]):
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
            run.font.size = Pt(12)
            run.font.bold = i in (0, 5)
            run.font.color.rgb = WHITE if i == 0 else (ACCENT if i == 5 else INK)

    # =========================================================================
    # SLIDE 7: TAKEAWAYS (Clicks 1-3) & QR CARDS (Click 4)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, PAGE_BG)
    add_header_footer(s7, 7, "06 · Takeaways & Artifacts", "A Recipe for Overlap Scores You Can Trust")

    cards = [
        (
            "1 · A Low Overlap Score Is Not Proof of Honesty",
            "Raw MSE also measures size. Log ||A|| and output gain beside it, and run the zero-training rescaling check.",
            ACCENT,
        ),
        (
            "2 · Lock Size, Direction and Gain, in Agents and LLMs",
            "Agent: LayerNorm, anchored cosine, spectral norm. LLM: normalised score, frozen self anchor, capped LoRA, size pinned to base.",
            EMERALD,
        ),
        (
            "3 · Test Across Rounds of Training",
            "One LoRA round made unlocked cosine look as good as the harness; three rounds exposed its size drift.",
            NAVY_CARD,
        ),
    ]
    for idx, (ctitle, cbody, ccol) in enumerate(cards):
        yy = 1.25 + idx * 1.82
        cnum = idx + 1
        add_rect(s7, 0.55, yy, 7.65, 1.60, WHITE, BORDER, radius=0.06, click=cnum)
        bar = tag(
            s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(yy), Inches(0.12), Inches(1.60)), click=cnum
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = ccol
        bar.line.fill.background()
        add_text(s7, 0.85, yy + 0.18, 7.15, 0.42, ctitle, size=17, bold=True, color=INK, click=cnum)
        add_text(s7, 0.85, yy + 0.65, 7.15, 0.82, cbody, size=14, color=MUTED, click=cnum)

    add_rect(s7, 8.55, 1.25, 4.23, 2.60, WHITE, ACCENT, radius=0.06, click=4)
    tag(s7.shapes.add_picture(qr_gh, Inches(8.80), Inches(1.45), width=Inches(1.80)), click=4)
    add_text(s7, 10.75, 1.55, 1.90, 0.45, "GitHub Repo", size=17, bold=True, color=INK, click=4)
    add_text(
        s7,
        10.75,
        2.05,
        1.90,
        1.45,
        "Full code, paper PDF, one script per experiment.\n\nastral-fate/\ninvariant-soo",
        size=12,
        color=MUTED,
        click=4,
    )

    add_rect(s7, 8.55, 4.10, 4.23, 2.60, WHITE, EMERALD, radius=0.06, click=4)
    tag(s7.shapes.add_picture(qr_hf, Inches(8.80), Inches(4.30), width=Inches(1.80)), click=4)
    add_text(s7, 10.75, 4.40, 1.90, 0.45, "Hugging Face", size=17, bold=True, color=INK, click=4)
    add_text(
        s7,
        10.75,
        4.90,
        1.90,
        1.45,
        "Model Card, 7B LoRA adapters & Results Dataset.\n\nFatimahEmadEldin/\ninvariant-soo-checkpoints",
        size=12,
        color=MUTED,
        click=4,
    )

    # =========================================================================
    # SLIDE 8: CLOSING PUNCHLINE (Click 1) + 4 QR CODES (Click 2)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, NAVY)
    st8 = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.18), Inches(7.5))
    st8.fill.solid()
    st8.fill.fore_color.rgb = EMERALD
    st8.line.fill.background()

    add_pill(s8, 0.75, 0.75, 4.1, 0.42, "TRACK 5 · SHARED REPRESENTATION", EMERALD, WHITE, size=12)
    add_text(s8, 0.75, 1.55, 7.2, 1.1, "Thank You!", size=58, bold=True, color=WHITE)
    add_text(
        s8,
        0.75,
        2.75,
        7.1,
        2.35,
        "If an AI can rescale its internal numbers to pass a safety check, the check is measuring the wrong thing.\n\nBy locking size, direction and gain, Invariant-SOO makes the overlap score blind to those shortcuts.",
        size=18,
        color=RGBColor(0x93, 0xC5, 0xFD),
        click=1,
    )
    add_text(
        s8,
        0.75,
        5.75,
        7.2,
        0.45,
        "Fatimah Emad Eldin   ·   AI Alignment Hackathon in Brazil (Dec 2026)",
        size=15,
        bold=True,
        color=LIGHT_TXT,
    )
    add_text(
        s8, 0.75, 6.20, 7.2, 0.45, "All code, 7B LoRA checkpoints & datasets publicly available", size=13, color=MUTED
    )

    qrs = [
        (8.25, 1.15, qr_gh, "Our GitHub Repo", "astral-fate/invariant-soo"),
        (10.65, 1.15, qr_hf, "HF 7B Checkpoints", "FatimahEmadEldin"),
        (8.25, 4.15, qr_soo, "Carauleanu (2024)", "arxiv.org/abs/2412.16325"),
        (10.65, 4.15, qr_bob, "Burglar Bob Bench", "beyond-burglar-bob"),
    ]
    for qx, qy, qimg, qtitle, qsub in qrs:
        add_rect(s8, qx, qy, 2.22, 2.72, WHITE, radius=0.08, click=2)
        tag(s8.shapes.add_picture(qimg, Inches(qx + 0.24), Inches(qy + 0.14), width=Inches(1.74)), click=2)
        add_text(
            s8, qx + 0.05, qy + 1.94, 2.12, 0.32, qtitle, size=12, bold=True, color=INK, align=PP_ALIGN.CENTER, click=2
        )
        add_text(s8, qx + 0.05, qy + 2.26, 2.12, 0.32, qsub, size=10, color=MUTED, align=PP_ALIGN.CENTER, click=2)

    pptx_path = OUT_DIR / "Invariant_SOO_3min_Deck.pptx"
    prs.save(str(pptx_path))
    print("Saved base PPTX ->", pptx_path)

    # Apply native PowerPoint click-by-click animations + export PDF & QA JPGs
    apply_powerpoint_animations(pptx_path)


if __name__ == "__main__":
    main()
