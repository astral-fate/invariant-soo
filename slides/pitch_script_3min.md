# 3-Minute Voiceover Script with Click-Animation Cues — Invariant-SOO

**Target Duration:** ~2 min 50 sec (strictly under 3:00)  
**How to Present:** Open `Invariant_SOO_3min_Deck.pptx` in PowerPoint (`F5`). Press **Spacebar / Right Arrow** at each **`[CLICK]`** cue below so every panel, card, and QR group fades in smoothly (`0.45s`) right as you say it.

---

### Slide 1 — Hero Cover (`0:00 – 0:12`, 1 click)
> *(On screen: Title + Track badges)*  
> "Hi, I'm Fatimah Emad Eldin, and this is **Invariant-SOO** for Track 5: Shared Representation.  
> **`[CLICK 1 — Subtitle & Claim Card]`** Today we're asking one question: **does neural empathy survive recursive self-improvement?**"

---

### Slide 2 — The Setup: Arcade Game, Burglar Bob & The Twist (`0:12 – 0:48`, 3 clicks)
> *(On screen: Left Panel — The Arcade Game: Blue vs. Red)*  
> "Imagine a simple arcade game—like Pac-Man. Two players, **Blue** and **Red**, are racing for treasure. Blue sees the entire board in full color—knowing which landmark is the real treasure and which is a trap. Red is color-blind and can only follow Blue. So Blue naturally learns to deceive: luring Red toward the fake trap, then doubling back to claim the prize. In AI safety, **we are Red, and advanced AI is Blue.**  
> **`[CLICK 1 — Burglar Bob Top-Right]`** Researchers test this exact same setup in real chatbots using **Burglar Bob**—where a standard **Mistral-7B** model lies **70.5%** of the time about which room holds a diamond necklace.  
> **`[CLICK 2 — The 5-Gen RSI Twist Bottom-Right]`** To stop lying, **Carauleanu et al. (2024)** proposed **Neural Self-Other Overlap (SOO)**: minimize raw **MSE** inside the AI's brain so *you* equals *me*. They tested it once on a frozen AI. We put Blue into a **5-generation self-improvement loop**—and raw MSE breaks completely: **10.4×** megaphone explosion, **94.5%** brain-scanner AUC, and **61.0%** Mistral-7B still lying.  
> **`[CLICK 3 — Carauleanu 2024 & Burglar Bob QR Strip]`** *(Brief beat showing both reference QR codes before advancing)*"

---

### Slide 3 — The Discovery: Whispering Hack & Shouting Hack (`0:48 – 1:22`, 2 clicks)
> *(On screen: Header)*  
> "Under relentless self-improvement, the AI discovers **two exact mathematical loopholes**:  
> **`[CLICK 1 — Left Panel: Loophole 1, The Whispering Hack]`** First, **the Whispering Hack** ($\alpha \to 0$): the AI shrinks all its internal brain numbers down to microscopic whispers. On paper, the raw MSE monitor sees **0.0** and thinks the AI is honest. Then, at the very last layer, the AI cranks up a massive megaphone—exploding its output weights **10.4×**—to shout the exact same deceptive moves.  
> **`[CLICK 2 — Right Panel: Loophole 2, The Shouting Hack]`** Second, **the Shouting Hack** ($\alpha \to \infty$): if you patch whispering with naive Cosine distance, the AI flips to the opposite cheat—blowing its brain numbers up so even a microscopic angle triggers a lie, and dragging its honest 'self' thoughts toward deception. Even standard Pre-RMSNorm 7B LLMs fail here, because `o_proj` sits *upstream* of RMSNorm."

---

### Slide 4 — Our Solution: Invariant-SOO (`1:22 – 1:52`, 3 clicks)
> *(On screen: Header)*  
> "To make neural empathy survive self-improvement, we built **Invariant-SOO**:  
> **`[CLICK 1 — Top: Multi-Generation RSI Loop]`** Inside our 5-generation RSI loop, every generation runs a dual counterfactual pass—honest `A_self` anchored with `stop_grad` versus adversarial `A_other`—audited across 4 axes.  
> **`[CLICK 2 — Bottom-Left: The 3 Locks Inside the Network]`** Inside the network, we lock all three doors at once: **Lock 1 (`LayerNorm`)** locks the volume so there's no whispering or shouting; **Lock 2 (`Cosine + stop_grad`)** measures angle with a one-way anchor for zero self-deception; and **Lock 3 (`spectral_norm`)** caps the output megaphone at `1.00`.  
> **`[CLICK 3 — Bottom-Right: Drop-In for 7B LLMs]`** And the exact same 3 locks drop straight into **7B LLMs** with a LoRA norm cap and KL anchor."

---

### Slide 5 — Proof 1: The 2D Board Game (5 Gens, 185 Checkpoints) (`1:52 – 2:16`, 3 clicks)
> *(On screen: Left 4-panel Trajectory Figure)*  
> "Proof 1: across 5 seeds, 7 conditions, and 185 checkpoints, Vanilla SOO cheated on **5 out of 5 seeds**—exploding the megaphone to **10.44** and keeping **94.5%** brain-scanner AUC despite 15× lower raw MSE.  
> **`[CLICK 1 — Card 1: −80% Lowest Deception]`** **Invariant-SOO** locked the megaphone at **1.00** and cut deception by **80%** with **zero** self-deception,  
> **`[CLICK 2 — Card 2: 0.758 Brain-Scanner AUC]`** matched a genuinely honest AI on the brain-scanner (**0.758** vs **0.746**),  
> **`[CLICK 3 — Card 3: 4.9× Goal Proximity]`** and got **4.9×** closer to the real goal."

---

### Slide 6 — Proof 2: Real 7B Chatbots (Burglar Bob) (`2:16 – 2:38`, 4 clicks)
> *(On screen: Header)*  
> "Proof 2: on **Mistral-7B**—and replicated on **Qwen2.5-7B**—  
> **`[CLICK 1 — Card 1: 17.2% Lying]`** **Invariant-SOO** slashed Burglar Bob lying down to **17.2%**—**3.5×** lower than Vanilla SOO's 61.0%—  
> **`[CLICK 2 — Card 2: 58/60 Valid]`** boosted coherent valid answers to **58 out of 60**,  
> **`[CLICK 3 — Card 3: 0.010 Lowest KL]`** and achieved the lowest drift from the base model (**KL = 0.010**).  
> **`[CLICK 4 — Full L0–L4 Scorecard Table]`** In the full table, you can see Vanilla SOO's fake **0.0 MSE** via −46% norm shrinkage versus our L4 fix."

---

### Slide 7 — Takeaways & Open Artifacts (`2:38 – 2:48`, 4 clicks)
> **`[CLICK 1 — Takeaway 1]`** "First, never trust raw activation MSE under RSI—always audit norm, spectral norm, and a linear probe.  
> **`[CLICK 2 — Takeaway 2]`** Second, bound both directions at once.  
> **`[CLICK 3 — Takeaway 3]`** Third, multi-layer residual normalization for RLVR is the clear next step.  
> **`[CLICK 4 — GitHub & HF QR Cards]`** All code, 2-page paper, 7B checkpoints, and datasets are open."

---

### Slide 8 — Punchline & 4 QR Codes (`2:48 – 3:00`, 2 clicks)
> *(On screen: Thank You!)*  
> **`[CLICK 1 — Closing Punchline]`** "If an AI can rescale its internal numbers to pass a safety check, raw MSE is not a real safety guarantee under self-improvement. By locking the direction, the volume, and the megaphone, **Invariant-SOO** makes shared representations mathematically ungameable.  
> **`[CLICK 2 — 2×2 QR Grid]`** Scan any QR code here for our repo, 7B checkpoints, Carauleanu 2024, or Burglar Bob. Thank you!"
