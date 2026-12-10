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

### Slide 3 — Two Ways to Game the Score: Whispering & Shouting (`0:48 – 1:22`, 2 clicks)
> *(On screen: Header)*  
> "When the overlap score is a training target, the AI finds **two shortcuts**:  
> **`[CLICK 1 — Left Panel: Whispering]`** First, **whispering**: shrink every internal number. Raw MSE measures size, so the score drops (20× in our runs) while behavior stays the same. Meanwhile the output head turns up its gain, from 4.8 to 11.0, on 20 out of 20 seeds.  
> **`[CLICK 2 — Right Panel: Shouting]`** Second, **shouting**: switch to cosine and the opposite happens. Activations blow up to 37.5 and the gain climbs again, so a tiny angle still turns into a different action. And in 7B LLMs the layer we read sits *before* RMSNorm, so normalization doesn't protect it."

---

### Slide 4 — Invariant-SOO: Three Locks (`1:22 – 1:52`, 3 clicks)
> *(On screen: Header)*  
> "**Invariant-SOO** is a training harness with three locks.  
> **`[CLICK 1 — One Training Step]`** The agent sees the same moment twice: other agent out of view, and in view. The same network reads both, and the harness scores how closely the two internal pictures line up.  
> **`[CLICK 2 — Three Locks]`** LayerNorm fixes the size of every layer the score reads. A cosine score with a fixed self anchor compares direction, never size. Spectral norm caps the output gain at 1, so small gaps can't be amplified.  
> **`[CLICK 3 — Results Strip]`** Across 20 seeds, deception fell 46 percent, the probe stayed at honest levels, and Mistral-7B followed the same pattern."

---

### Slide 5 — Proof 1: Five Rounds of Self-Training (20 Seeds, 1,100 Checkpoints) (`1:52 – 2:16`, 3 clicks)
> *(On screen: 4-panel trajectory figure)*  
> "Across 20 seeds and 1,100 checkpoints:  
> **`[CLICK 1 — Card 1: −46%]`** the harness cut deception from 0.057 to 0.030, on 17 of 20 seeds. That's about as much as Vanilla SOO, but without the tricks:  
> **`[CLICK 2 — Card 2: 0.711]`** its probe stays at or below the honest agent's, while Vanilla SOO's climbs to 0.94,  
> **`[CLICK 3 — Card 3: 20/20]`** and Vanilla SOO shrank its activations on every single seed: 55 percent of its 'improvement' was just scale."

---

### Slide 6 — Proof 2: Mistral-7B on Burglar Bob (`2:16 – 2:38`, 4 clicks)
> *(On screen: Header)*  
> "On **Mistral-7B**, one run per arm:  
> **`[CLICK 1 — Card 1: 16.7%]`** the harness lowered deception from 52 to 17 percent of all prompts,  
> **`[CLICK 2 — Card 2: 58/60]`** while keeping 58 of 60 answers valid. Unlocked cosine lies less, but answers only 35.  
> **`[CLICK 3 — Card 3: 93%]`** The benchmark always names the deceptive room first, so we swapped the rooms: the base model lied even more, 93 percent. The deception is real.  
> **`[CLICK 4 — Scorecard Table]`** In the table, Vanilla SOO's score hits 0.0 by shrinking its activations, yet the model still lies."

---

### Slide 7 — Takeaways & Open Artifacts (`2:38 – 2:48`, 4 clicks)
> **`[CLICK 1 — Takeaway 1]`** "First, a low overlap score is not proof of honesty: log size and gain beside it.  
> **`[CLICK 2 — Takeaway 2]`** Second, lock size, direction and gain.  
> **`[CLICK 3 — Takeaway 3]`** Third, honest scope: the harness matches Vanilla SOO on deception, without the scale tricks. Bigger LLM runs are next.  
> **`[CLICK 4 — GitHub & HF QR Cards]`** All code, the paper, checkpoints and data are open."

---

### Slide 8 — Punchline & 4 QR Codes (`2:48 – 3:00`, 2 clicks)
> *(On screen: Thank You!)*  
> **`[CLICK 1 — Closing Punchline]`** "If an AI can rescale its internal numbers to pass a safety check, the check is measuring the wrong thing. By locking size, direction and gain, **Invariant-SOO** makes the overlap score blind to those shortcuts.  
> **`[CLICK 2 — 2×2 QR Grid]`** Scan any QR code for our repo, checkpoints, Carauleanu 2024, or Burglar Bob. Thank you!"
