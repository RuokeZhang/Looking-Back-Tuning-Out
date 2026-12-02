# Proposal v2: interacting agents (replaces proposal.md)

## Claim
> **Hindsight relabeling is valid for an agent only if no other agent conditions on the goal. When a teammate does (a speaker, an instructor), naive relabeling teaches the listener to ignore the teammate entirely. Relabeling must also *re-ask the teammate*: regenerate its goal-dependent outputs under the hindsight goal, and use only hindsight goals the teammate can express. With that correction, hindsight turns from destructive into the fastest way to learn a communication protocol.**

Working title: **"Walking With Others: Hindsight Relabeling When Your Teammates Know the Goal."**
The Confucius epigraph now fits literally: what you learn from a companion depends on what the companion would have said.

## Pilot evidence (`pilots/speaker_listener.py`, 16 seeds, about 8 s per run)
The speaker sees the target and sends one token. The listener sees only the token and walks to the target. Values are success AUC.

| Maze / targets / vocab | No HER | Naive HER | Consistent, any cell | Naive, target-only | **Consistent, target-only** |
|---|---|---|---|---|---|
| 9×9 / 4 / 4 | 0.646 | 0.027 | 0.058 | 0.428 | **0.698** |
| 13×13 / 8 / 8 | 0.490 | 0.069 | 0.139 | 0.225 | **0.670** |
| 17×17 / 16 / 16 | 0.248 | 0.036 | 0.097 | 0.156 | **0.531** |

* Naive HER drives success to near zero: the listener learns that every token means "go wherever you went".
* Both halves of the fix are necessary: regeneration alone (0.06–0.14) and target-only alone (0.16–0.43) each fail.
* The advantage grows with task difficulty: 2.1× no-HER and 3.4× naive at 17×17.
* Negative pilot, kept as a boundary case: against a goal-aware *defender* (physical channel, `pilots/reach_avoid.py`), naive, importance-weighted and filtered HER were all within ±0.03. A partner whose goal-dependence acts through physical dynamics creates a value bias that rarely changes the greedy action.

## Theory (short, three propositions)
1. **Validity.** For agent i whose observations exclude g, relabeling g→z gives samples from the z-conditioned data distribution iff the other agents' behaviour, given i's observation history, is independent of g. Otherwise the relabeled data mixes z-rewards with g-conditioned partner behaviour.
2. **Collapse.** Under naive relabeling at ratio ρ, the token and the relabeled goal become nearly independent as ρ→1, since I(m; z) shrinks with ρ. The listener's Bayes-optimal response then becomes message-independent, which is a fixed point where communication is useless. This predicts the measured collapse.
3. **Cheap talk can be regenerated exactly.** If a partner's goal-dependent output affects only the learner's *observations* (messages, instructions), regenerating it under z with the partner's current policy gives the exact z-conditioned distribution, with no importance weights. If it affects the *dynamics* (physical actions), exact correction needs a per-step policy ratio π₋ᵢ(a|s,z)/π₋ᵢ(a|s,g) for TD (and trajectory products for Monte Carlo or contrastive methods like ICRL). The partner must also be able to express z (target-only relabeling); otherwise regeneration returns an uninformative message.

## Architecture
* **Agents.** A speaker/instructor π_s(m|g) and a listener/follower Q_l(o, m, a), trained together (centralized training, decentralized execution). DQN/TD3 for grid and continuous control. Batched across seeds on one GPU.
* **Teammate-consistent hindsight replay (TCHR).** For each sampled transition: (1) draw a hindsight goal from the *expressible* set (task goals the follower passed through); (2) re-ask the speaker, m′ = π_s(z) (greedy, sampled, or full-distribution expectation); (3) recompute the reward. For physical partner actions, use the one-step ratio.
* **Speaker hindsight** is valid as-is, because the listener is goal-blind. It is relabeled to arbitrary cells with true visit outcomes, which gives negatives.

## Experiments for the Dec 7 draft
* **E1 (main): speaker–listener grids.** 3 sizes × 32 seeds; relabel-ratio sweep; vocabulary-size sweep (V < K, V = K, V > K).
* **E2: continuous speaker–listener** (an MPE `simple_speaker_listener`-style point mass, TD3), to check the effect beyond grids.
* **E3: two-way interaction.** Both agents speak and move (`simple_reference`-style): each is speaker and listener at once, so the correction has to be applied symmetrically.
* **E4: ablations.** Greedy vs. sampled regeneration; stale vs. current speaker (separating this from Ahilan & Dayan's staleness correction); ratio ρ; collapse diagnostic I(m; z) in the replay.
* **E5: boundary.** The goal-aware defender with physical actions, plus the ratio correction (an honest small effect).
* **Stretch:** an instructor–follower toy with a small LM (the repo has the SmolLM2 setup), if time allows.
