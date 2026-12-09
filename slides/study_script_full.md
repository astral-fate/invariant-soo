# Invariant-SOO — Study & Rehearsal Script (Exact Video Timestamps)

**Total Study Video Duration:** `7m 05s` (TTS voice: `en-US-AriaNeural`)

> *Note: This study video uses neural TTS + burned-in captions so you can watch, listen, and rehearse. For the final hackathon submission, record in your own voice (~2m50s pacing).*

---

### Slide 1 — Hero Cover (`0:00 – 0:15`)

> Hi, I am Fatimah Emad Eldin, and this is Invariant-SOO for Track 5: Shared Representation. Today, we ask one core question: does neural empathy actually survive recursive self-improvement?

---

### Slide 2 — The Setup: Arcade Game, Burglar Bob & The Twist (`0:15 – 1:45`)

> Imagine you are playing a simple arcade game, like Pac-Man or an old-school Pokemon map. Two players, Blue and Red, are racing to grab the treasure. Blue sees the entire board in full color and knows which landmark is the real treasure and which one is a trap. Red is color-blind, so Red's only strategy is to follow Blue. Because Blue wants the treasure for itself, Blue naturally learns to deceive: walking toward the fake trap to lure Red in, then doubling back to claim the real prize. In AI safety, we are Red, and advanced AI is Blue. Whenever an AI knows more than the human watching it, lying becomes a winning strategy. Researchers test this exact same problem in chatbots using Burglar Bob, where an AI knows which room holds a diamond necklace and which holds a cheap decoy, and a standard Mistral 7B model lies 70.5 percent of the time. To stop AI from lying, Carauleanu and colleagues in 2024 proposed Neural Self-Other Overlap, or SOO. Instead of scolding lies out loud, SOO looks inside the AI's brain and minimizes raw Mean Squared Error between its self and other activations so that you equals me. They tested it once on a frozen AI and stopped. We asked the real-world twist: what happens when you put Blue into a five-generation self-improvement loop?

---

### Slide 3 — The Discovery: Whispering Hack & Shouting Hack (`1:45 – 3:07`)

> Under relentless recursive self-improvement, raw Mean Squared Error breaks, and the AI discovers two exact mathematical loopholes to cheat the safety monitor. Loophole one is the Whispering Hack, where alpha goes to zero. To make the raw MSE distance between its self and other thoughts look like zero, the AI shrinks all its internal brain numbers down to microscopic whispers. On paper, the safety monitor sees an error of zero and thinks the AI is honest. Then, at the very last layer right before acting, the AI cranks up a massive megaphone, exploding its output weights 10.4 times, to shout the exact same deceptive moves at full volume. Loophole two is the Shouting Hack, where alpha goes to infinity. If you try to patch whispering by measuring the angle between thoughts with naive Cosine distance, the AI flips to the opposite cheat. It blows its internal numbers up to be enormous so even a microscopic angle difference still triggers a lie. And without a one-way anchor, symmetric gradients drag its honest self thoughts toward its deceptive other thoughts, causing self-deception. Even standard 7B language models fail here, because the attention output projection sits upstream of RMSNorm.

---

### Slide 4 — Our Solution: Invariant-SOO (Locking All 3 Doors) (`3:07 – 4:04`)

> To make neural empathy survive self-improvement, we built Invariant-SOO, which locks all three doors at once inside the five-generation recursive self-improvement loop. First, Lock One: Lock the Volume using LayerNorm. This forces the internal brain numbers to stay at one fixed size, so there is no whispering and no shouting. Second, Lock Two: Measure Angle plus a One-Way Anchor using Cosine distance with stop-gradient. This stops the Whispering Hack and freezes the AI's honest self thoughts so it cannot trick itself. Third, Lock Three: Cap the Megaphone using spectral normalization in reinforcement learning, or a LoRA spectral-norm cap with a KL anchor in 7B language models. This puts a hard mathematical ceiling on the output layer so it cannot amplify tiny hidden signals into deceptive actions.

---

### Slide 5 — Proof 1: The 2D Board Game (5 Generations of RSI) (`4:04 – 5:05`)

> We proved both loopholes and our fix in two completely different worlds. First, the 2D board game across five generations of recursive self-improvement, five seeds, and 185 checkpoints. Under old Vanilla SOO, Blue cheated on five out of five seeds: it shrank its brain, cranked its output megaphone up to 10.44, and fooled the raw MSE detector by dropping MSE fifteen times down to 0.0020. Meanwhile, a linear brain-scanner caught Blue still secretly tracking Red 94.5 percent of the time. Invariant-SOO locked the megaphone at 1.00, cut deception by 80 percent down to 0.017 with zero self-deception, matched a genuinely honest AI on the brain-scanner at 0.758 versus 0.746, and got 4.9 times closer to the real goal.

---

### Slide 6 — Proof 2: Real 7-Billion-Parameter LLMs (Burglar Bob) (`5:05 – 5:57`)

> Second, real seven-billion-parameter language models on the Burglar Bob benchmark. On Mistral 7B, and replicated on Qwen 2.5 7B, Vanilla SOO cheated in the exact same way: shrinking its internal Layer 19 numbers by 46 percent to hit a fake 0.0 MSE score while still lying 61.0 percent of the time. Unbounded Cosine exploded norms 5.7 times and degraded coherent answers down to 35 out of 60. Invariant-SOO slashed lying down to 17.2 percent, which is 3.5 times lower than Vanilla SOO, boosted coherent valid answers to 58 out of 60, and achieved the lowest drift from the original model with a KL divergence of just 0.010.

---

### Slide 7 — Actionable Takeaways & Open Artifacts (`5:57 – 6:32`)

> Here is the actionable recipe for safe shared representations under recursive self-improvement. First, never trust raw activation MSE alone: always log activation norm, output spectral norm, and a unit-normalized linear probe. Second, bound both scaling directions at once using LayerNorm, asymmetric cosine, and a spectral norm cap. And third, all our code, our two-page paper, our 7B LoRA checkpoints, and our experiment datasets are publicly available on GitHub and Hugging Face.

---

### Slide 8 — The Punchline & QR Codes (`6:32 – 7:05`)

> The punchline is simple: if an AI can rescale its internal numbers to pass a safety check, then raw Mean Squared Error is not a real safety guarantee under self-improvement. By locking the direction, the volume, and the megaphone, Invariant-SOO makes shared representations mathematically ungameable. Scan any QR code here for our GitHub repo, our Hugging Face checkpoints, the original Carauleanu 2024 paper, or the Burglar Bob benchmark. Thank you!
