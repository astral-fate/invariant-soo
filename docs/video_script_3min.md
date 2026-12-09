# 3-Minute Self-Narrated English Video Script — `Invariant-SOO` (Track 5: Shared Representation)
*(Target length: ~415 words ≈ 2 min 45 sec at a clear, natural pace. Must be narrated in English in your own voice!)*

---

### [0:00 – 0:25] Hook & The Core RSI Problem *(Show Slide 1: Title + Hackathon Question)*
"Hi, I'm [Your Name], submitting to Track 5: Shared Representation.  
One of the AI Alignment Foundation's most promising alignment techniques is Neural Self-Other Overlap — or SOO — which reduces deception by minimizing raw MSE between a model's hidden activations when thinking about itself versus another agent.  
It works well as a one-shot patch. But this hackathon asks a harder question: **does neural empathy survive recursive self-improvement?**"

### [0:25 – 1:05] The Two Mathematical Loopholes *(Show `fig0_architecture_invariant_soo.png`, Section 2)*
"When we analyzed SOO under recursive optimization, we uncovered two exact mathematical loopholes.  
In a 2-layer Leaky ReLU network, positive homogeneity lets an optimizer shrink hidden weights and biases by $\alpha < 1$ and amplify the output head $W_{\text{out}}$ by $\alpha^{-2}$.  
The policy stays **100% mathematically identical**, while Layer-1 MSE shrinks by $\alpha^2$ and Layer-2 MSE shrinks by $\alpha^4$ toward zero — completely fooling raw-MSE deception detectors!  
And if you simply swap MSE for scale-invariant Cosine distance, optimization flips to the *dual* loophole: inflating activation norms toward infinity to saturate the output head from tiny angular differences."

### [1:05 – 1:45] Experimental Setup *(Show `fig0_architecture_invariant_soo.png`, Sections 1 & 3)*
"To test this empirically, we built a vectorized PyTorch re-implementation of the paper's MADDPG Physical Deception environment and extended it to **5 generations of bounded Recursive Self-Improvement** — combining adversarial self-play with top-20% elite self-distillation across **7 controlled conditions and 5 seeds (185 evaluated checkpoints)**:  
Honest and Deceptive baselines, Vanilla SOO, a matched L2 activation-shrinkage control, Cosine Norm-SOO, Asymmetric Stop-Gradient SOO, and our proposed fix: **Invariant-SOO** — combining scale-invariant cosine overlap, `stop_gradient(A_self)`, parameter-free LayerNorm on $h_2$, and spectral normalization on $W_{\text{out}}$."

### [1:45 – 2:35] Live Results *(Show `fig1_rsi_trajectories.png` + Table 2)*
"On 5 out of 5 seeds, the results confirmed both loopholes in textbook fashion.  
Look at Panel B and Panel D: across 5 RSI generations, **Vanilla SOO** suppressed overt deception, yet suffered a severe **monitorability failure** — collapsing its activation norm to **1.52** and exploding its output-head spectral norm to **10.4×**. Its raw MSE dropped **15×** down to 0.0020, mimicking the Honest Baseline, yet Panel C shows a linear probe still recovered Red's presence at **94.5% AUC**!  
Meanwhile, naive **Cosine SOO** triggered the exact dual loophole, inflating activation norms to **42.3**.  
And in a cross-modality **Llama-3.2-1B** Transformer diagnostic, both loopholes reappeared verbatim: Vanilla SOO shrank norms by 30%, while unconstrained Cosine exploded norms **10.3×**!  
Now look at the blue curve — **Invariant-SOO**: it locked $\sigma_{\max}(W_{\text{out}})$ at **1.00**, achieved the **lowest deception rate (0.017 — down 80%)**, **zero self-deception**, dropped Probe AUC to **0.758** — matching the Honest Baseline — and recovered **4.9×** primary-goal proximity relative to the deceptive policy."

### [2:35 – 2:55] Takeaway & Close *(Show Summary Slide)*
"The lesson for Track 5 is concrete: raw activation-MSE penalties are gameable under RSI. To build shared representations that genuinely survive recursive self-improvement, they must be **scale-invariant, asymmetric, and Lipschitz-bounded**.  
Thank you!"
