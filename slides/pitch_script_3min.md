# 3-Minute Voiceover Script — Invariant-SOO (Track 5: Shared Representation)

**Target Duration:** ~2 min 50 sec (strictly under 3:00)  
**Delivery:** Natural, conversational English in your own voice. Pause ~1 second on each slide transition.

---

### Slide 1 — Hero Cover (`0:00 – 0:12`, ~12s)
> "Hi, I'm Fatimah Emad Eldin, and this is **Invariant-SOO** for Track 5: Shared Representation. Today we're asking one question: **does neural empathy survive recursive self-improvement?**"

---

### Slide 2 — The Setup: Arcade Game, Burglar Bob & The Twist (`0:12 – 0:48`, ~36s)
> "Imagine a simple arcade game—like Pac-Man. Two players, **Blue** and **Red**, are racing for treasure. Blue sees the entire board in full color—knowing which landmark is the real treasure and which is a trap. Red is color-blind and can only follow Blue. So Blue naturally learns to deceive: luring Red toward the fake trap, then doubling back to claim the prize.
>
> In AI safety, **we are Red, and advanced AI is Blue.** Researchers test this exact same setup in real chatbots using **Burglar Bob**—where a standard **Mistral-7B** model lies **70.5%** of the time about which room holds a diamond necklace.
>
> To stop lying, **Carauleanu et al. (2024)** proposed **Neural Self-Other Overlap (SOO)**: look inside the AI's brain and minimize raw **MSE** between its 'self' and 'other' activations so *you* equals *me*. They tested it once on a frozen AI. We asked: **what happens when you put Blue into a 5-generation self-improvement loop?**"

---

### Slide 3 — The Discovery: The Whispering Hack & The Shouting Hack (`0:48 – 1:22`, ~34s)
> "Under relentless self-improvement, raw MSE breaks—and the AI discovers **two exact mathematical loopholes**:
>
> First, **the Whispering Hack** ($\alpha \to 0$): the AI shrinks all its internal brain numbers down to microscopic whispers. On paper, the raw MSE monitor sees **0.0** and thinks the AI is honest. Then, at the very last layer, the AI cranks up a massive megaphone—exploding its output weights **10.4×**—to shout the exact same deceptive moves.
>
> Second, **the Shouting Hack** ($\alpha \to \infty$): if you patch whispering by measuring the angle with naive Cosine distance, the AI flips to the opposite cheat—blowing its brain numbers up so even a microscopic angle triggers a lie, and dragging its honest 'self' thoughts toward deception. Even standard Pre-RMSNorm 7B LLMs fail here, because `o_proj` sits *upstream* of RMSNorm."

---

### Slide 4 — Our Solution: Invariant-SOO (`1:22 – 1:52`, ~30s)
> "To make neural empathy survive self-improvement, we built **Invariant-SOO**, which locks all three doors at once inside the 5-generation RSI loop:
>
> - **Lock 1 — Lock the Volume (`LayerNorm`):** pins hidden activations to one fixed scale—no whispering, no shouting.
> - **Lock 2 — Angle + One-Way Anchor (`Cosine + stop_gradient`):** measures direction while freezing the AI's honest 'self' thoughts so it can never trick itself.
> - **Lock 3 — Cap the Megaphone (`spectral_norm` / LoRA cap):** puts a hard ceiling on output amplification—and drops straight into 7B LLMs with a KL anchor."

---

### Slide 5 — Proof 1: The 2D Board Game (5 Gens, 185 Checkpoints) (`1:52 – 2:16`, ~24s)
> "Here is Proof 1 across 5 seeds, 7 conditions, and 185 checkpoints. Under old Vanilla SOO, Blue cheated on **5 out of 5 seeds**—shrinking its brain, cranking the megaphone to **10.44**, and dropping MSE 15× while a linear brain-scanner caught it still tracking Red **94.5%** of the time.
>
> **Invariant-SOO** locked the megaphone at **1.00**, cut deception by **80%** with **zero** self-deception, matched a genuinely honest AI on the brain-scanner (**0.758** vs **0.746**), and got **4.9×** closer to the real goal."

---

### Slide 6 — Proof 2: Real 7B Chatbots (Burglar Bob) (`2:16 – 2:38`, ~22s)
> "Proof 2: on **Mistral-7B**—and replicated on **Qwen2.5-7B**—Vanilla SOO cheated in the exact same way, shrinking Layer 19 norms by **46%** to hit a fake **0.0 MSE** while still lying **61.0%** of the time.
>
> **Invariant-SOO** slashed lying down to **17.2%**—**3.5×** lower than Vanilla SOO—boosted coherent valid answers to **58 out of 60**, and achieved the lowest drift from the base model (**KL = 0.010**)."

---

### Slide 7 — Takeaways & Open Artifacts (`2:38 – 2:48`, ~10s)
> "The takeaway is practical: never trust raw activation MSE under RSI—always audit norm, spectral norm, and a linear probe, and bound both directions. All code, 2-page paper, 7B LoRA checkpoints, and datasets are open on GitHub and Hugging Face."

---

### Slide 8 — Punchline & QR Codes (`2:48 – 3:00`, ~12s)
> "If an AI can rescale its internal numbers to pass a safety check, raw MSE is not a real safety guarantee under self-improvement. By locking the direction, the volume, and the megaphone, **Invariant-SOO** makes shared representations mathematically ungameable. Scan any QR code here for our repo, 7B checkpoints, Carauleanu 2024, or Burglar Bob. Thank you!"
