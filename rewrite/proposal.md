# Proposal: one claim for the rewrite

## The claim

> **How useful a hindsight goal is depends on the population of learners, not on one learner. A learner's own short-horizon improvement cannot tell it which relabeled goals to train on. The choice can be learned across a population of learners, and a teacher meta-trained on paired population comparisons transfers to tasks it has not seen.**

Working title: **"Walking With Others: Hindsight Goals Are Chosen by the Population, Not the Learner."** This keeps the Confucius framing ("when I walk with two others, one of them can be my teacher"), but now the literal reading is right: the teacher is learned from other learners.

### Why this claim and not the current one

* The current draft's core results (coupling at fixed marginals, `Γ = μᵀHμ + tr(HΣ)`, Taylor certificates) are already covered by GraB, DPP minibatches, Zhu et al. 2019 and cubic-regularization bounds (`literature_review.md` §0). Its own practical tests found no usable gain: 0/192 learned-critic decisions cleared the bounds, and audits needed 10⁵–10⁶ seeds.
* That history is evidence *for* the new claim. The draft kept trying to read the value of a relabeling decision off a single learner at a single checkpoint, and that signal is (i) exactly zero at stationary points and plateaus, and (ii) swamped by training noise everywhere else.
* No prior work we found (a) shows that per-learner relabeling signals are uninformative, or (b) meta-learns the hindsight distribution across a population. ERO, L2T, L2RW, DataRater and the draft's App. E all use per-learner signals. HFR and HIPI compute relabel distributions analytically. PBT tunes hyperparameters by selection, but it does not learn a context-conditioned relabel policy that transfers.

## Evidence from today's pilots (`pilots/`, GPU, minutes each)

| Pilot | Result |
|---|---|
| `gcmaze.py`: does the relabel rule matter? | 13×13 four-rooms, 8 seeds: future-HER at ratio 0.2 → **0.84** success, standard 0.8 → 0.57, 1.0 → 0.09. Room for a teacher exists. |
| `signal_pilot.py`: do short-horizon signals predict the long-run best ratio? | At the plateau checkpoint the true-return signal is **exactly 0 in 76%** of branches. Across checkpoints, Spearman correlation with the 100-iteration outcome is −0.19 to +0.13 for all four signals (true success, discounted return, own-value "bootstrapped" signal, witness critic). Top-1 match is near chance (0.2). |
| `ceiling.py`: how predictable is one learner at all? | Two independent continuations of the *same* student under each ratio agree only at **r = 0.07–0.42** on which ratio helps. The population means agree at **r = 0.92–0.96**. Per-student noise SD is 2–3× the ratio effect. |
| `context_sweep.py`: does the best rule depend on context? | Yes. Best future ratio is **0.2** on 9×9 (AUC 0.65 vs 0.50 for HER-0.8), **0.5** on 13–17, and **0.8** on 21. One fixed ratio is not optimal everywhere. |

My original first choice was "train the teacher against a bootstrapped value instead of the return". The signal pilot **falsified** it: bootstrapped signals were just as uninformative. That is why the proposal moved to the population claim.

## New architecture (meta-learning + multi-agent)

1. **Student population.** N goal-conditioned learners in parallel on one GPU (batched networks, already built in `pilots/agents.py`): DQN-HER on grid mazes, TD3-HER on the repo's arm/gate/pendulum tasks. Each student trains on its own task context (maze size, slip, layout, horizon).
2. **Teacher** `π_φ(relabel source | features)`. A small network outputs a per-sample distribution over {original goal, near future, far future, final, any-episode}. Its features are things the student can observe: the student's recent original-goal success rate, training progress, Δt to the candidate goal, and the candidate's distance to the original goal. With a stationary teacher, this one network can represent both schedules (relabel less as success rises) and context dependence.
3. **Meta-training through population comparisons.** Antithetic evolution strategies. Paired students share task, seed and common random numbers, and use φ ± σε. The teacher's reward is the paired difference in original-goal success AUC over a long horizon. The pairing removes most of the per-learner noise measured in `ceiling.py`. (Goldie et al. 2025 found ES competitive for meta-learning RL components.)
4. **Theory (short, honest).** (a) The first-order meta-gradient vanishes at stationary points, and every order vanishes on flat plateaus. For greedy/argmax policies the return is piecewise constant, so one-step return teachers get zero signal almost everywhere. (b) An SNR statement: with per-learner noise variance σ² and effect δ, per-learner selection needs δ ≫ σ, while a population of N paired learners needs δ ≫ σ/√N. Keep one proposition from the old paper (cross-curvature at saddles) as the mechanism for why the signal is second-order.

## Planned experiments (step 3), each with a pre-stated falsifier

* **E1, signal failure at scale.** Repeat the signal and ceiling pilots on 3 maze families + 2 continuous tasks, 64+ students. *Falsified if* any per-learner short-horizon signal reaches Spearman > 0.5 with the long-run outcome.
* **E2, per-learner teachers fail.** An ERO/L2T-style teacher (REINFORCE on the student's own k-step improvement) vs. a random relabel schedule. *Falsified if* it beats the best fixed ratio with a paired CI.
* **E3, population teacher transfers (main result).** Meta-train on 9/13/17 mazes with slip ∈ {0, 0.4}; test on held-out sizes (11, 15, 19, 21), slip 0.2, and new door layouts. Compare against HER-0.8, best fixed ratio tuned on the training contexts, per-context oracle fixed ratio, and PBT run on the test context. *Falsified if* the teacher does not beat the tuned fixed ratio on held-out contexts (paired 95% CI over ≥ 32 seeds).
* **E4, continuous control.** Transfer the teacher (re-meta-trained for TD3) across arm/gate/pendulum variants from the repo.
* **E5, what was learned.** Plot the teacher's relabel distribution against student success and context. Ablate features.

If E3 fails, the paper becomes a clean negative/diagnostic paper (E1 + E2 + ceiling + PBT). That is still one clear claim: per-learner relabeling signals are uninformative, and only population statistics are reliable.

## Alternatives considered

* **B, cross-agent hindsight.** In a multi-agent population, relabel one agent's trajectories as goals for others, and learn who learns from whom. Overlaps CER and SUPER. Higher engineering cost, weaker gap.
* **C, salvage the coupling theory.** Reframe it as noise shaping (tr(HΣ)) for HER. Low novelty after GraB/Zhu, and no practical gain was demonstrated.
* **D, bootstrapped-value teacher.** Falsified by today's pilot (see above).
