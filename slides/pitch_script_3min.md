# Invariant-SOO: 3-Minute Voiceover (final results: e9 RL 20 seeds, e10 Mistral 3 seeds, e11 iterated Mistral)

Press Space at each [CLICK]. About 470 spoken words: 3:00 at about 155 words a minute, so keep a brisk, steady pace.

**Slide 1: Cover (0:00–0:10)**
Hi, I'm Fatimah Emad Eldin, and this is Invariant-SOO, for Track 5: Shared Representation.
[CLICK 1] Our question: when an AI keeps training itself, does an honesty check still measure honesty?

**Slide 2: The setup (0:10–0:38)**
Picture a game. Blue sees the whole board; Red can't, so it follows Blue. Blue learns to lead Red into a trap. In AI safety, we are Red.
[CLICK 1] On the Burglar Bob test, Mistral-7B sends the burglar to the wrong room in 58 percent of its answers.
[CLICK 2] Self-Other Overlap, or SOO, trains a model so that thinking about others looks the same inside as thinking about itself. We put it inside a loop of self-training.
[CLICK 3] (one-second pause on the QR codes)

**Slide 3: Two shortcuts (0:38–1:00)**
There, the model games the score instead of becoming honest.
[CLICK 1] Whispering: Vanilla SOO scores raw distance, so the model shrinks its numbers, and turns up its output volume from 4.8 to 11, on all 20 seeds.
[CLICK 2] Shouting: score the angle only, and the numbers blow up ten times instead.

**Slide 4: Three locks, in the agent and in the LLM (1:00–1:35)**
Invariant-SOO closes both with three locks.
[CLICK 1] The network reads one moment twice, other player hidden and visible, and we score how well the two pictures line up.
[CLICK 2] In the game agent, the locks live in the network: LayerNorm fixes size, the score compares direction against a frozen self, and spectral norm caps the volume at one.
[CLICK 3] In a 7-billion-parameter LLM we can't rebuild the network, so the locks go into training: we normalise the layer we read, compare against a frozen self, cap the fine-tuning update, and pin activation size to the base model. The others lock nothing.

**Slide 5: Proof 1, the game (1:35–1:58)**
Across 20 seeds and 12 training setups:
[CLICK 1] deception fell from 0.081 to 0.035, on 15 of 20 seeds. That matches Vanilla SOO, though it's not significant after correction.
[CLICK 2] The difference is how: our probe stays near the honest agent, while Vanilla SOO's climbs above the liar's.
[CLICK 3] Remove any one lock and its number blows up: volume back to 4.8, size to 40.

**Slide 6: Proof 2, Mistral-7B (1:58–2:35)**
On Mistral-7B, three seeds, both room orders:
[CLICK 1] after one round of training, our harness cut deceptive answers from 58 to 3 percent, with about 100 of 120 answers still valid.
[CLICK 2] Vanilla SOO stays at 34 to 38 percent. The original recipe gets near zero only because the model breaks: at most 4 valid answers out of 120.
[CLICK 3] But one round hides a problem: activations still grow, even under the harness. So we trained for three rounds with the size lock: size stays at the base model's, while unlocked cosine doubles, and drift is a third of cosine's.
[CLICK 4] (one-second pause on the table)

**Slide 7: Takeaways (2:35–2:48)**
[CLICK 1] A low overlap score is not proof of honesty.
[CLICK 2] Lock size, direction and volume, in small agents and in LLMs.
[CLICK 3] Test across rounds of training, not once.
[CLICK 4] All code, checkpoints and data are open.

**Slide 8: Close (2:48–3:00)**
[CLICK 1] If rescaling numbers passes a safety check, the check measures the wrong thing. Invariant-SOO makes the score blind to that.
[CLICK 2] Scan any code here. Thank you!

---
Sources: results/e9_rl_full/stats_summary.json (RL, 20 seeds, one Holm family of 18 tests); results/e10_mistral_seeds/mistral_seed{0,1,2}.json (120 answers each); results/e11_mistral_iterated/iterated_seed{0,1,2}.json (round 3).
