# Slide-by-Slide 3-Minute Video Script — `Invariant-SOO` (Track 5: Shared Representation)
*(Total spoken length: ~415 words ≈ **2 min 50 sec** at a calm, clear pace — safely under the 3:00 cap. Record in English, in your own voice!)*

---

### Slide 1 — Hero Cover `[0:00 – 0:18]` *(18s)*
"Hi, I'm Fatimah, submitting **Invariant-SOO** to Track 5: Shared Representation.  
Neural Self-Other Overlap — or SOO — is one of the AI Alignment Foundation's most promising ways to reduce deception.  
It works well as a one-shot patch. But this hackathon asks: **does neural empathy survive recursive self-improvement?**"

### Slide 2 — The RSI Problem `[0:18 – 0:42]` *(24s)*
"Our answer is **no** — not in its standard form.  
Under 5 generations of recursive self-improvement, Vanilla SOO explodes its output-head spectral norm to **10.4×**, cuts raw MSE **15×** so it looks honest to detectors, yet a linear probe still decodes hidden adversary awareness at **94.5% AUC**.  
And in **Mistral-7B**, Vanilla SOO hits **0.0 MSE** while staying **61% deceptive**!"

### Slide 3 — Two Mathematical Loopholes `[0:42 – 1:10]` *(28s)*
"Why? We uncovered **two exact mathematical loopholes**.  
First, in Leaky ReLU networks, positive homogeneity lets an optimizer shrink hidden weights by $\alpha < 1$ and amplify $W_{\text{out}}$ by $\alpha^{-2}$. The deceptive policy stays **100% identical**, while raw MSE collapses toward zero.  
Second, if you simply swap MSE for naive Cosine distance, optimization flips to the **dual loophole**: inflating activation norms toward infinity — **42×** in RL and **5.7×** in Mistral-7B — to saturate outputs from tiny angular differences."

### Slide 4 — Our Solution: `Invariant-SOO` `[1:10 – 1:35]` *(25s)*
"To close **both** loopholes at once, we built **Invariant-SOO**.  
It combines three simple ingredients:  
one, **scale-invariant cosine overlap** to block $\alpha \to 0$ collapse;  
two, **asymmetric `stop_gradient` on `A_self`** to anchor solo honesty;  
and three, **parameter-free LayerNorm plus spectral-norm bounding** — making the head 1-Lipschitz on a bounded sphere so neither shrinkage nor inflation can occur."

### Slide 5 — Proof 1: 5-Generation RL RSI `[1:35 – 2:05]` *(30s)*
"We tested 7 controlled conditions across **5 seeds and 185 checkpoints** in vectorized MADDPG Physical Deception.  
Look at the orange Vanilla SOO curve: output spectral norm explodes past **10×** while Probe AUC climbs to **0.945**.  
Now look at the blue **Invariant-SOO** curve: it locks $\sigma_{\max}$ at **1.00**, cuts behavioral deception **80%** to `0.017` with **zero self-deception**, brings Probe AUC down to **0.758** — matching the Honest Baseline — and recovers **4.9×** primary-goal proximity over the deceptive policy."

### Slide 6 — Proof 2: Real 7B Transformers `[2:05 – 2:30]` *(25s)*
"We then validated this on **Mistral-7B** — the exact model and layer from the original SOO paper — plus **Qwen2.5-7B**, with KL-anchored `q/v` LoRA.  
Vanilla SOO shrank norms 46% and stayed **61% deceptive**. Unbounded Cosine exploded norms **5.7×** and broke 25 of 60 answers.  
**Invariant-SOO** slashed deception **4.1×** down to **17.2%**, boosted valid answers to **58 out of 60**, halved norm inflation, and achieved the **lowest KL divergence**."

### Slide 7 — Takeaways & Artifacts `[2:30 – 2:45]` *(15s)*
"Everything — our 2-page PDF, reproducible code, claims ledger, and 7B LoRA checkpoints — is live on GitHub and Hugging Face via these QR codes.  
The takeaway is clear: **never trust raw activation MSE under RSI — bound both directions.**"

### Slide 8 — Closing `[2:45 – 2:55]` *(10s)*
"Shared representations survive recursive self-improvement only when they are **scale-invariant, asymmetric, and Lipschitz-bounded**.  
Thank you!"
