# Results: the communication trap in hint-conditioned self-training (pilot)

Design and metrics: `DESIGN.md`. Code: `pilot.py` (tiny transformer, synthetic), `lm_pilot.py` (SmolLM2-360M-Instruct
+ LoRA). Runs: `sweep.sh`, `lm_sweep.sh`. Tables: `summary_table.md`, `lm_summary_table.md`. Figures: `pilot.png`,
`lm_pilot.png`. Per-seed results: `results/`, `lm_results/`. All runs on one RTX 5090 (balerion). Synthetic runs: 8 seeds
per cell, 1.5M sampled answers each. LM runs: 3 seeds per cell, 51k sampled answers each. Mean ± s.e. over seeds.

## 1. Synthetic: a protocol must form (tiny transformer, arbitrary codeword hints)

Main comparison at ρ=0.8, perfect teacher (q=1), sampling temperature τ=1:

| rule | accuracy | hint use | follow / stay (counterfactual) | I(K;M) in training samples | seeds with hint use > 0.05 |
|---|---|---|---|---|---|
| none | 0.679 ± 0.004 | 0.447 ± 0.004 | 0.665 / 0.036 | 1.83 bits | 8/8 |
| standard | 0.304 ± 0.003 | **0.008 ± 0.002** | 0.286 / 0.277 | 0.03 bits | 0/8 |
| TCHR | **0.813 ± 0.006** | **0.550 ± 0.006** | 0.806 / 0.028 | 1.97 bits | 8/8 |

* **The trap reproduces.** Under standard relabeling the student answers $x$ or $y$ (the two copy operations; 53% / 49% of
  answers) whatever the hint says. It follows a counterfactual hint exactly as often as it stays (0.286 vs 0.277), and
  the training samples carry 0.03 of the 2 bits the teacher sends. TCHR keeps the full channel (1.97 bits) and beats no
  relabeling on accuracy and hint use, so it keeps the benefit of relabeling (more positive samples) without the harm.
* **It also blocks skill learning.** With a perfect hint, the standard-relabeling student computes $x+y$ correctly 5% of
  the time and $xy$ 12% of the time, against 58% / 67% under TCHR. A student that ignores the hint only practises the
  default skill. This is the analogue of the paper's listener that only reaches the nearest landmark.
* **Graded in ρ, not a threshold** (q=1, τ=1). Standard hint use is 0.318, 0.276, 0.202 and 0.008 at ρ = 0.2, 0.4, 0.6, 0.8.
  TCHR stays at 0.49–0.55 throughout, and no relabeling gives 0.447. This matches the paper's "no sharp critical ratio".
* **Robust to teacher noise and temperature.** At q=0.75: standard 0.003 vs TCHR 0.230 vs none 0.257 (ρ=0.8), and standard
  0.145 vs TCHR 0.236 at ρ=0.5. At τ=0.5: standard 0.000, TCHR 0.198, none 0.086. At τ=2: standard 0.019, TCHR 0.703,
  none 0.681. With a noisy teacher TCHR is no better than no relabeling on hint use, as the paper's proposition allows.
* **Caveat: slowed down, not strictly locked in.** For a cross-entropy learner, the DESIGN.md argument predicts that
  standard relabeling multiplies the odds of following by only 1/ρ per round of self-training. The data agree. At ρ=0.6,
  hint use climbs steadily (0.02 → 0.20 over training). At ρ=0.8 it creeps from 0.001 to 0.008 over 1.5M answers. Within
  any realistic budget that is a trap, but it is a delay rather than the absorbing state the argmax model predicts.

## 2. Pretrained LM (SmolLM2-360M-Instruct + LoRA, plain-integer arithmetic, ρ=0.8, 3 seeds)

| hints | rule | hint use at start → end | accuracy at end | follow / stay at end |
|---|---|---|---|---|
| codewords ("Hint: charlie golf.") | none | 0.02 → 0.674 ± 0.082 | 0.913 ± 0.087 | 0.920 / 0.027 |
| | standard | 0.02 → **0.198 ± 0.028** | 0.454 ± 0.031 | 0.420 / 0.189 |
| | TCHR | 0.02 → **0.731 ± 0.005** | **1.000** | 1.000 / 0.000 |
| natural ("Hint: multiply the two numbers.") | none | 0.20 → 0.753 ± 0.014 | 1.000 | 1.000 / 0.000 |
| | standard | 0.20 → 0.676 ± 0.014 | 0.939 ± 0.011 | 0.937 / 0.022 |
| | TCHR | 0.20 → 0.746 ± 0.011 | 1.000 | 1.000 / 0.000 |

* **With hints that have no prior meaning, the trap transfers to a pretrained LM.** Under standard relabeling the model
  answers $x$ in 69% and $y$ in 31% of shuffled-hint cases, and never answers $x+y$ or $xy$. Hint use rises only slowly
  (0.20 after 51k answers). TCHR and no relabeling reach 0.67–0.73 within about 15k answers, and TCHR is perfect on all
  3 seeds.
* **With natural-language hints the model already understands, the effect mostly disappears.** Standard relabeling only
  slows learning (hint use 0.68 vs 0.75, accuracy 0.94 vs 1.00), and it never pushes hint use below its starting value.
  This matches the paper's switch experiment: the trap prevents a protocol from *forming* far more than it *destroys*
  one that exists.

## Interpretation and limits

* The mechanism is the paper's (Lemma 1 and Proposition 1): relabeled samples keep a hint written for $g$ while the
  target becomes the student's own answer, so replay teaches "after hint $g$, give your default answer". Regenerating the
  hint removes it. The relabeled goal is an operation index, not a free-form answer (see DESIGN.md). Without that
  restriction there is no hint to regenerate, and the analogy to TCHR does not hold.
* **Where it matters for LLMs:** whenever the hint channel is not already grounded, for example learned or compressed
  hint formats, a co-trained hint writer (Sun et al. 2026), or latent/soft-token messages between models. With fluent
  natural-language hints, pretraining has already grounded the channel and standard hindsight relabeling (e.g. HIR-style
  relabeling that keeps the original instruction or hint) mostly costs speed.
* **Not tested:** real datasets (GSM8K/MATH), multi-step solutions, hints that leak the answer, a learned teacher, models
  above 360M, and RL objectives with negative rewards (all runs use filtered SFT: failures get weight 0). The LM cells have
  3 seeds. The synthetic task is a 23×23 lookup with 4 operations.

## Recommendation

**Appendix, with one sentence in the discussion. Not main text.** The synthetic result is clean (8/8 seeds, a graded ρ
dependence, robust to q and τ) and shows that the mechanism is not specific to particle environments or Q-learning. The
LM codeword result is a useful existence proof. But the setting is toy-sized, and the honest LLM takeaway is conditional:
with natural hints the effect is mostly a slowdown (0.68 vs 0.75). A main-text claim about LLMs would invite exactly the
"high-variance, not needed" objection the reviewer raised. Suggested appendix content: the main-comparison table, the ρ
sweep panel of `pilot.png`, and the two-panel `lm_pilot.png` with the codeword/natural contrast. Suggested discussion
sentence: *"In a pilot with a 360M-parameter language model trained on its own answers to hinted arithmetic problems,
standard relabeling suppresses the use of hints whose meaning must be learned (hint use 0.20 vs 0.73 with TCHR) but only
slows learning of natural-language hints (0.68 vs 0.75), in line with the trap preventing a protocol from forming rather
than destroying one (Appendix X)."*
