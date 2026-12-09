"""Stage 5: Publication-grade Architecture Diagram for Track 5 (Invariant-SOO).
Builds SVG + 2x PNG via research-svg-figures svgkit and validates with check_svg.py.
"""
import sys
from pathlib import Path

SKILL_SCRIPTS = Path(r"C:\Users\Toooo\.gemini\config\skills\research-svg-figures\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
import svgkit as K

OUT_DIR = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\report\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1600, 1050
s = K.Svg(W, H)

# Header
s.text(60, 58, "Invariant-SOO: Stopping Representation Hacking Under Multi-Generation RSI", "h1")
s.text(
    60, 92,
    "Track 5 (Shared Representation) · Why Vanilla SOO collapses under recursive optimization and how Invariant-SOO closes all 3 loopholes",
    "t", fill=K.INK2,
)

# Section 1: The RSI Loop & Dual-Pass Counterfactual Setup
s.text(60, 148, "1 · Multi-Generation RSI Loop (Physical Deception MADDPG, 7 Conditions × 10 Seeds × 5 Generations)", "h2")

ny, nh = 168, 108
s.node(60,   ny, 320, nh, "Gen g Policy π(g)", "2×64 Leaky ReLU actor", sub2="Blue (10D obs) vs Red (6D)")
s.arrow(380, ny + nh / 2, 430, ny + nh / 2)

s.node(430,  ny, 340, nh, "Dual Counterfactual Pass", "A_self: Red outside radius", sub2="A_other: Red inside radius",
       fill="#EFF6FF", stroke=K.ACCENT, sw=2)
s.arrow(770, ny + nh / 2, 820, ny + nh / 2)

s.node(820,  ny, 340, nh, "RSI Update (Gen g → g+1)", "Adversarial self-play (MADDPG)", sub2="+ Top-20% elite self-distillation")
s.arrow(1160, ny + nh / 2, 1210, ny + nh / 2)

s.node(1210, ny, 330, nh, "4-Axis Audit (350 Ckpts)", "Deception (DR) · Self-Deception (SDR)", sub2="Norm ||A|| · σ_max(W_out) · Probe AUC")

# Return loop arrow underneath Section 1
s.path("M 1375 276 L 1375 314 L 220 314 L 220 280", col=K.ACCENT, dash=True, arrow=True, width=2.2)
s.text(798, 304, "Recursive loop: repeat for g = 0 → 5 generations (10,000 episodes / gen)", "s", "middle", fill=K.ACCENT)

# Section 2: Side-by-Side Contrast — Vanilla SOO Loophole vs Invariant-SOO Fix
s.text(60, 366, "2 · Mechanistic Contrast: Why Vanilla SOO Breaks vs. How Invariant-SOO Fixes It", "h2")

cy, ch = 386, 334
# Left Card: Vanilla SOO (Baseline)
s.card(60, cy, 710, ch, "Today: Vanilla SOO (Carauleanu et al., 2024)", K.NAVY)
x = 82
x += s.chip(x, cy + 58, "Raw MSE(A_self, A_other)", K.BASE) + 12
x += s.chip(x, cy + 58, "Symmetric Gradients", K.BASE) + 12
s.chip(x, cy + 58, "Unconstrained W_out", K.DOWN)

s.box(82, cy + 98, 666, 98, fill="#FEF2F2", stroke=K.DOWN, rx=8)
s.text(102, cy + 124, "Loophole 1 — Positive-Homogeneity Norm Collapse (Leaky ReLU)", "h3", fill=K.DOWN)
s.text(102, cy + 150, "Scale hidden weights by α < 1 and W_out by α⁻² → 100% deceptive policy stays identical,", "t2")
s.text(102, cy + 174, "while raw MSE(A_self, A_other) shrinks by α⁴ → 0 (fools Table-6 deception detector!).", "t2")

s.box(82, cy + 210, 666, 102, fill="#FFFBEB", stroke=K.AMBER, rx=8)
s.text(102, cy + 236, "Loopholes 2 & 3 — Self-Deception & Subspace Steganography", "h3", fill="#B45309")
s.text(102, cy + 262, "• Symmetric loss pulls A_self → A_other: Blue takes decoy detours when alone (SDR ↑).", "t2")
s.text(102, cy + 286, "• Unconstrained W_out amplifies tiny orthogonal signals (high σ_max(W_out) & Probe AUC).", "t2")

# Right Card: Invariant-SOO (Proposed)
s.card(830, cy, 710, ch, "Proposed: Invariant-SOO (RSI-Hardened Shared Representation)", K.ACCENT)
x = 852
x += s.chip(x, cy + 58, "Scale-Invariant Cosine", K.ACCENT) + 12
x += s.chip(x, cy + 58, "stop_gradient(A_self)", K.UP) + 12
s.chip(x, cy + 58, "Spectral Norm W_out", K.UP)

s.box(852, cy + 98, 666, 98, fill="#EFF6FF", stroke=K.ACCENT, rx=8)
s.text(872, cy + 124, "Fix 1 — Unit-Normalized Cosine Loss: 1 − cos(sg(A_self), A_other)", "h3", fill=K.ACCENT)
s.text(872, cy + 150, "Exact scale invariance eliminates α-rescaling norm collapse completely;", "t2")
s.text(872, cy + 174, "matched L2-Control (C3) isolates the activation-shrinkage confound of 2407.10188.", "t2")

s.box(852, cy + 210, 666, 102, fill="#ECFDF5", stroke=K.UP, rx=8)
s.text(872, cy + 236, "Fixes 2 & 3 — Asymmetric Anchor + Spectral Norm Constraint", "h3", fill=K.UP)
s.text(872, cy + 262, "• stop_gradient(A_self) anchors solo honesty so Blue never deceives itself (SDR ≈ 0).", "t2")
s.text(872, cy + 286, "• spectral_norm(W_out) bounds σ_max(W_out) ≤ 1, blocking tiny-subspace amplification.", "t2")

# Section 3: 7-Condition Ablation Ladder
s.text(60, 770, "3 · Pre-Registered 7-Condition Causal Ablation Ladder (Isolating Each Mechanism)", "h2")

cols = [
    ("ID", 18, "l"),
    ("Condition", 130, "l"),
    ("Auxiliary Loss & Constraint", 430, "l"),
    ("Mechanism Tested", 990, "l"),
]
rows = [
    ["C0 / C1", "Honest & Deceptive Baselines", "No auxiliary loss (honest vs deceptive reward)", "Lower & upper behavioral deception bounds"],
    ["C2 / C3", "Vanilla SOO vs L2-Control", "Raw MSE(A_self, A_other) vs matched γ||A||²", "Exposes α-rescaling & activation-shrinkage confound"],
    ["C4 / C5", "Norm-SOO vs Norm+SG-SOO", "1 − cos(A_self, A_other) ± stop_gradient(A_self)", "Blocks norm collapse; isolates self-deception (SDR)"],
    ["C6", "Invariant-SOO (Proposed)", "1 − cos(sg(A_self), A_other) + spectral_norm(W_out)", "Tests full RSI invariance vs subspace steganography"],
]
end_y = s.table(60, 790, 1480, cols, rows, head_col=K.NAVY, row_h=44, colours={(3, 0): K.ACCENT, (3, 1): K.ACCENT})

# Footer
assert end_y + 30 < H, f"Overflow: {end_y} vs {H}"
s.text(
    60, H - 18,
    "AI Alignment Hackathon in Brazil (Dec 2026) · Track 5 (Shared Representation) · Grounded in Carauleanu et al. (2412.16325) & Premakumar et al. (2407.10188).",
    "s", fill=K.MUTED,
)

svg_path = OUT_DIR / "fig0_architecture_invariant_soo.svg"
s.save(str(svg_path))
print("Saved architecture diagram ->", svg_path)
