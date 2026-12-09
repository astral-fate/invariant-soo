# Editorial Decision Letter & Prioritized Revision Roadmap (`academic-paper-reviewer` v1.11.1)

**Manuscript:** *Does Neural Empathy Survive Recursive Self-Improvement? Dual Representation-Hacking Loopholes and Scale-Invariant Fixes for Self-Other Overlap*  
**Panel Executed:** 4 Role-Separated Seats (Seat 2: Methodology · Seat 3: Domain · Seat 4: Perspective · Seat 5: Devil's Advocate; Seat 1 excluded per user instruction).  
**Calibration Status:** `NOT_CALIBRATED`  
**Editorial Decision:** **Major Revision (High Accept / Top-Contender Potential Once Calibrated)**

---

## Editorial Synthesis
All four role-separated reviewers converged on the same core assessment: **the mechanistic discovery is genuinely strong, novel, and directly actionable for Track 5** — proving that raw-MSE Self-Other Overlap (`2412.16325`) suffers an $\alpha \to 0$ norm-collapse loophole under iterated optimization, that naive Cosine SOO flips to the dual $\alpha \to \infty$ norm-inflation loophole, and that `Invariant-SOO` (`1 - cos(sg(A_self), A_other)` + `LayerNorm(h2)` + `spectral_norm(W_out)`) closes both loopholes while matching Honest's latent Probe AUC (`0.758` vs `0.746`).

However, the panel unanimously flagged **10 concrete factual, mathematical, statistical, and framing issues** that a sharp AIAF/AE Studio reviewer would immediately catch. **Every single one of these 10 issues is fixable directly in `main.tex`, `references.bib`, and `make_numbers_tex.py` without changing the strict 2-page budget.**

---

## Prioritized Revision Roadmap (10 Consensus Must-Fix Items)

| Priority | Category | Consensus Finding (Seats) | Exact Fix for `main.tex` / `references.bib` |
|---|---|---|---|
| **P0-1** | **Factual Code Error** | Limitations falsely attributes Honest's `0.746` Probe AUC to "collision-avoidance awareness of Red" — no collision physics/penalty exists in `VectorizedPhysicalDeception` *(Seat 5)*. | Replace with: *"passive linear projection of `rel_red_vis` observation coordinates through unregularized first-layer weights."* |
| **P0-2** | **Math Precision** | Rescaling `(W_1, W_2, W_out) -> (αW_1, αW_2, α^{-2}W_out)` omits biases and shrinks `h1` MSE by `α²` and `h2` MSE by `α⁴` (`O(α²)`, not uniformly `α⁴`) *(Seats 3, 5)*. | State `(W_1, b_1, W_2, b_2, W_out, b_out) -> (αW_1, αb_1, αW_2, α²b_2, α^{-2}W_out, b_out)` shrinking Layer-1 MSE by `α²` and Layer-2 MSE by `α⁴` (`O(α²) -> 0`); cite Dinh et al. (2017). |
| **P0-3** | **Missing Co-Authors** | `references.bib` omits **Kirsten Ziman** and **Michael S. A. Graziano** from `premakumar2024selfmodeling` (`2407.10188`) *(Seat 3)*. | Restore full author list immediately; add Dinh (2017), Chen (`2507.21509`), Sahoo (`2603.06333`), Nghiem (`2606.07631`). |
| **P0-4** | **Behavioral vs. Mechanistic Framing** | `C2 Vanilla SOO` still suppressed overt `DR` (`0.020` vs `C6`'s `0.017`) and `RTR` (`1.1%` vs `1.1%`, $p=0.875$) *(Seats 2, 5)*. | Frame `C2`'s failure accurately as **mechanistic / monitorability failure** (defeating raw-MSE detectors while retaining `0.945` Probe AUC and `10.44` `σ_max`). |
| **P0-5** | **Negative Alignment Tax Calibration** | `C1` was rewarded to detour to Fake; `C6` (`-0.083`) still trails `C0 Honest` (`-0.036`) by `2.3×` *(Seats 4, 5)*. | Replace unqualified "negative alignment tax" with *"recovers `4.9×` primary-goal proximity relative to `C1 Deceptive` (`-0.083` vs. `-0.405`, narrowing the gap to `C0 Honest`'s `-0.036` while outperforming all other SOO variants)."* |
| **P0-6** | **Checkpoint Count & `C6` Confounds** | `C0` is static Gen-0 only $\implies$ **`185` unique evaluated checkpoints**, not `210`. `C6` bundles `LayerNorm(h2)` (pinning `||h2_out|| = 8.0` inside `acts`) + `spectral_norm(W_out)` prior to Gen-0 FT *(Seats 2, 3, 5)*. | Update `210` $\to$ `185` in `make_numbers_tex.py` & `main.tex`; disclose `LayerNorm(h2)` norm-pinning, bundled ablation, `v_anchor` on `obs_self`, and `12.8k` + `4.8k`/gen schedule. |
| **P0-7** | **Statistical Transparency** | Manuscript reports only uncorrected one-sided `p=0.031`, omitting `p_2-sided = 0.0625` (exact $N=5$ floor) and `p_holm = 0.313` *(Seats 2, 5)*. | Report `5/5` directional seed agreement alongside `one-sided p=0.031`, `two-sided p=0.0625`, and `Holm-adjusted p=0.313` (noting $N=5$ power floor). |
| **P0-8** | **Exp 2 Transformer Honesty** | `L3` omits LayerNorm/spectral-norm; LoRA included `o_proj` (upstream of `post_attention_layernorm`) with no LM/KL anchor; `Probe AUC = 1.000` is a $d=2048 \gg n=24$ ceiling effect; `0.0000` hides `27×` *(Seats 2, 3, 4, 5)*. | Frame Sec. 3.1 transparently as an **optimization-geometry diagnostic**; format Table 2 Raw MSE in scientific notation (`9.1e-4`, `0.0`, `3.4e-5`, `1.9e-4`); explain RMSNorm/`o_proj` placement & $d \gg n$ probe ceiling; note frontier LLMs need multi-layer residual norm + LoRA norm bounding (not clamping `lm_head`). |
| **P0-9** | **`C5` SDR & Table 1 Bolding** | `C5` has `SDR = 0.150` (vs `C4` & `C6` `0.000`), and `C5` AUC (`0.757`) slightly beats `C6` (`0.758`) *(Seats 2, 3, 4, 5)*. | Report `C5` `SDR = 0.150` vs `C6` `0.000` inline; unbold `C6` AUC (or note `0.757` vs `0.758` tie within `0.001`). |
| **P0-10** | **Numeric Consistency** | Fig. 1 caption says `10×` MSE (vs `15×` in text); Sec. 3 says `5×` GE (vs `4.9×` in Abstract) *(Seats 2, 3, 4, 5)*. | Standardize everywhere to **`15×`** and **`4.9×`**. |
