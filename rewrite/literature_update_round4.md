# Round 4 (Dec 2026): new replay rules to test, and a literature update

This adds to `literature_update_round3.md` and `literature_update_2023_2026.md`. Part 1 proposes rules for
`jaxmarl_her/her_slk.py`. Part 2 covers papers that are not yet in `refs.bib` or the earlier rounds. ✔ means I saw a
title and abstract (or an abstract-level summary) through web search or an arXiv fetch in this session. "Snippet only"
means the search surfaced the paper but I did not open it.

---

## 0. What the new reweighting runs already tell us

The first `results/rep/run.log` lines (32 seeds, ρ=0.8, sparse) show the following:

| Setting | none | standard | TCHR | **reweight** |
|---|---|---|---|---|
| MLP K=3, learned speaker: success | 0.253 | 0.330 | 0.508 | **0.216** (msg-use 0.141, AUC 0.059) |
| Attn K=3, learned: success / AUC | 0.818 / 0.370 | 0.346 / 0.245 | 0.851 / 0.623 | **0.754 / 0.321** |
| Attn K=3, perfect speaker: success | 0.856 | – | – | **0.855** (AUC 0.417) |
| Attn K=3, q=0.75: success / msg-use / AUC | 0.647 / 0.345 / 0.299 | 0.343 / 0.006 / 0.232 | 0.554 / 0.260 / 0.364 | **0.578 / 0.269 / 0.195** |

Reading:

- With a near-deterministic speaker, the weight π_s(m|z)/π_s(m|g) is about ε/K for every relabel that changes the goal.
  The rule therefore discards inconsistent relabels and behaves like no relabeling: it avoids the trap but loses
  relabeling's speed.
- This splits the question cleanly. Removing inconsistent samples is enough to escape the trap. TCHR's extra speed comes
  from adding consistent positives.
- The paper's sentence "weighting ... is an alternative we have not tested" can now become a tested result.
- At q=0.75, no relabeling beats both TCHR and reweighting in final success (0.647). This matches Prop. 1's partial
  lock-in for TCHR at q=0.75, ρ=0.8. It motivates the adaptive-ρ rule (R6) and the expected-message rule (R7).

---

## Part 1: New replay rules and learner-side fixes

Notation follows `update()`:

- `g0`, `m0`: stored goal and message.
- `ach`: on-target hindsight goal. `rel`: relabel mask. `goal`: reward goal.
- `msg` / `moh`: the message the listener trains on.
- `speak()`: speaker query. `pim(m,k)`: channel likelihood (already defined for code 8).
- `cGM`, `cZM`: co-occurrence counts in the carry.

New codes go in `CODE` (line 84) and in the `rel` condition (line 249).

Ranked by expected value for the paper.

### R1. Logged-channel TCHR: regenerate from an empirical channel, not the speaker (code `tchr_emp`)

**Idea.** Replace the query to the speaker's *current policy* with a draw from the empirical channel p̂(m|z). That
channel is estimated from the (g0, m0) pairs already in replay: a decayed count matrix that is never reset, unlike
`cGM`. The relabeled message is m' ~ p̂(·|z).

**Why it matters.** The main limitation in the paper is that "TCHR needs the teammate's current policy". This rule
needs only logged (goal, message) pairs, so it applies to frozen partners, human logs, or a speaker that cannot be
re-queried. Prop. 1 depends only on the channel statistics (q), so it predicts the same lock-in boundary as TCHR when
the speaker is stationary.

**Test.**
- **Win:** consistency with the *channel* is what matters, not access to the policy. This widens the method's scope.
- **Loss with a learned speaker but a win with the fixed speaker:** co-adaptation and staleness of p̂ matter. This is a
  clean measurement of how much TCHR relies on the current policy.

**Implementation.**
- Add `C` (K×K) to the carry, updated as `C = λC + one_hot(g0)ᵀone_hot(m0)` over the minibatch (or over the new
  episodes in `ep`).
- Replace `m_goal` by `jax.random.categorical(r5, log(C[goal]+α))`.
- About 8 lines.

**Cost.** Negligible, and cheaper than TCHR because there is no network call.

**Risk.** Low. Early in training p̂ is close to uniform, so the rule starts out like masking with noise. Use α
smoothing.

### R2. Belief (QMDP) listener: relabel the goal, decode the message separately (code `belief`)

**Idea.** Factor the listener into two parts:
- a goal-conditioned navigator Q(o, k, a), trained with *standard* HER (valid, because the navigator sees the goal);
- a message decoder b(k|m), taken from the row-normalised replay counts of (g0, m0).

It acts by argmax_a Σ_k b(k|m) Q(o,k,a). This is centralised training (goal labels in replay), which TCHR already
assumes because it recomputes rewards for z.

**Why it matters.** This is the obvious reviewer alternative: "why not decode the goal and run ordinary HER?" The trap
cannot arise by construction, because messages never enter the TD target.
- If it matches or beats TCHR, the trap is specific to *end-to-end message-conditioned value learning*. That sharpens
  the mechanism claim, and the paper must then say where TCHR is needed: goals the listener has no label space for,
  multi-turn dialogue, LLM hints.
- If it loses, for example with an unreliable or many-word speaker, or when the protocol must be shaped jointly, that is
  evidence for TCHR.

**Test.** Whether the trap is about learning a dictionary inside Q or about relabeling per se. The mid-episode swap
test still applies, because b changes when the word changes.

**Implementation.**
- Train: the listener's comm slot carries `one_hot(goal)` in place of `moh`. With the attention listener the query
  comes from the goal one-hot.
- Act (rollout, evaluate, intervene, crossplay): compute Q for all K goal inputs (vmap over `jnp.eye(K)`) and mix them
  with `b = C[:, m]/C[:, m].sum()`.
- The counts must be threaded into the acting functions.
- About 25 lines.

**Cost.** K forward passes per acting step: 3× to 12× in rollout. With K=12 that is roughly 2–4× wall time.

**Risk.** Medium. A strong result could reframe the contribution, so it must be run before submission rather than
raised by a reviewer.

### R3. Counterfactual-goal TCHR: relabel to any task goal, not only the achieved one (code `tchr_any`)

**Idea.**
- With probability ρ₂, relabel to a uniformly drawn task goal k (reached or not) and regenerate m' ~ π_s(·|k).
- Recompute the reward, which is mostly 0.
- Optionally mix this with on-target TCHR (ρ₁).

By Remark 1, every such sample is a valid counterfactual transition under cheap talk, so these are consistent hindsight
*negatives*.

**Why it matters.** It separates TCHR's two ingredients: consistency, and reward density from on-target goals.
- In Prop. 1 these samples add nothing to w_n beyond what the channel implies, so they never cause lock-in.
- Expected ordering: none ≈ tchr_any < TCHR(on-target) in speed, and all three escape the trap. Standard relabeling
  stays trapped.

**Test.**
- If tchr_any is clearly *better* than none, consistent counterfactual data helps on its own: "words matter, because
  reaching z under word m_k gives 0".
- If it matches none, the gain is reward density.
- Either result goes into the mechanism section. It also answers the pilot's warning about arbitrary-cell relabels:
  arbitrary *task* goals are fine.

**Implementation.**
- `kany = jax.random.randint(r?, (B,), 0, K)`.
- `goal = where(rel_any, kany, goal)`, then the same `m_goal` regeneration.
- About 5 lines.

**Cost.** The same as TCHR.

**Risk.** Low.

### R4. Separate goal head for relabeled samples (the "skill head") plus the masking diagnosis (codes `goalhead`, `dropmsg`)

**Idea.**
- Relabeled samples train the navigator through a *goal* input: a separate query embedding f_goal(one_hot(z)) in the
  attention listener, or a dedicated goal slot plus flag in the MLP.
- Unrelabeled samples train through the message input.
- Keys, values and the Q head are shared, so HER still teaches movement. The message embedding sees only unrelabeled
  (g, m) pairs.

**Why it matters (A): a fix that needs no speaker access.** I(K;M) on the message pathway equals I(G;M).

**Why it matters (B): it explains why masking fails.** Masking reaches success of 0.002, *below* the 1/K
message-blind policy, even at ρ=0.2. That points to a function-approximation pathology rather than lost information.

The leading hypothesis: navigation gets learned in an input context the listener never sees at test time. Masked
relabeled samples are on-target and almost always rewarded. Message-present samples are rewarded only when the true
goal is reached. So the network learns "∅ means navigate and get reward", while Q(o, m, ·) stays flat. A flat Q gives
a random walk, and a random walk gives about 0 success when success is defined by ending within 0.1.

**Diagnostic grid (each about 3 lines), 32 seeds:**
1. `dropmsg`: zero the message w.p. ρ *without* relabeling the goal. If this also collapses, the null context itself
   breaks learning, not its pairing with relabeled goals.
2. `mask` with relabeled samples routed to a *separate* parameter copy. If it recovers to "none", the cause is
   interference through shared weights.
3. Log mean Q(o,∅,·) against Q(o,m,·) and the action gap of Q(o,m,·) over training.

**Prediction.** The goalhead rule ≈ TCHR in speed, with no trap, for the perfect speaker. It is weaker for the learned
speaker, because nothing aligns the word embedding with the goal embedding. An alignment loss would fix that, but it
needs the decoder of R2.

**Implementation.** The attention net gets a `goal` argument and a second query MLP selected by a flag column in the
observation. There is room in the padding. About 20 lines for attention and about 15 for the MLP.

**Cost.** About 1×.

**Risk.** Medium. The architecture changes, so R4 should be compared at matched parameter count.

**Bookkeeping bug to fix regardless.** `cKM` is updated with `msg`, not with the masked `moh`. For codes 5–7, the logged
I(K;M) therefore counts messages that the listener never saw. Report I(K;M) for the masking variants only after
counting zeroed rows as a separate symbol.

### R5. Message-consistent goal selection (keep the logged message, choose the hindsight goal) (code `mcgs`)

**Idea.**
- Collect all landmarks reached after t, not just the first: `near.any(1)` gives a K-vector.
- Pick the relabel goal among them with weight p̂(m0|k), using R1's counts.
- If none of them is consistent (weight below a threshold), keep g0.

The message is never changed, so this is "relabel only with goals the message is consistent with".

**Why it matters.** This is the posterior-weighted version of reweighting. It keeps relabeling's density whenever the
listener passes the named landmark at any later point, not only first. It needs no speaker access.

**Test.**
- With a deterministic speaker it should sit between reweight and TCHR.
- If it is ≈ reweight, consistent achieved goals are rare when the listener does not listen. That is a direct
  measurement of the trap's self-confirmation, because the listener never creates the consistent data it would need.
- Report the fraction of samples with a consistent achieved goal over training. That curve is the "self-confirming"
  quantity made visible.

**Implementation.** About 10 lines, reusing `near` (line 240).

**Cost.** Negligible.

**Risk.** Low. It is partly redundant with reweight.

### R6. Grounding-gated relabeling ratio (adaptive ρ from Lemma 1) (code `adaptive`)

**Idea.**
- Set ρ_t = min(ρ_max, (1−c)·Î(G;M) / max(Î(G;M) − Î(Z;M), δ)), using EMA counts of `cGM` and `cZM`.
- This keeps the Lemma-1 bound (1−ρ)I(G;M)+ρI(Z;M) ≥ c·I(G;M).
- Relabeling is light while the listener ignores the speaker and heavy once it grounds.
- Variant: switch from none to standard once message use passes a threshold. Appendix "switch" suggests that standard
  relabeling erodes an *established* protocol only slowly.

**Why it matters.** This is a speaker-free practitioner fix derived from the theory. It also tests the "prevents
formation vs destroys" claim.

**Test.**
- If adaptive standard HER reaches TCHR-level message use, the trap is a formation problem that can be controlled
  through ρ.
- If it erodes later, consistency is needed throughout.
- Contrast with Prop. 1: Prop. 1 says lock-in depends on ρ through state geometry, not through I(Z;M). If the I(Z;M)
  gate fails while a Prop.-1 gate (ρ < 1/(1+γ^{Δ}) at the median Δ) works, Prop. 1 is the better guide.

**Implementation.** EMA matrices in the carry, `rho = f(mutual_info(...))`, and the comparison `rel = uniform < rho`.
About 12 lines.

**Cost.** Negligible.

**Risk.** Medium. The plug-in Î(Z;M) is noisy and can rise without reference, as the PL result shows.

### R7. Expected-message TD (marginalise TCHR over π_s(·|z)) (code `tchr_exp`)

**Idea.**
- For each relabeled sample, replace the single draw m' with the expectation:
  L = Σ_m π_s(m|z)(Q(o,m,a) − y(o',m))².
- Use `pim` for the fixed speaker, or the softmax speaker policy at the code-8 temperature.
- Optionally apply the same to unrelabeled samples with π_s(·|g0), which is an expected A&D refresh.

**Why it matters.**
- Prop. 1 depends only on the *expected* replay distribution, so it predicts the same lock-in boundary as TCHR (for
  example, still failing at q=0.75, ρ=0.8). Only variance should change.
- If tchr_exp rescues q=0.75, ρ=0.8, the observed lock-in is partly a sampling or variance effect, and Prop. 1's
  account is incomplete. That is a sharp test of the theory.

**Implementation.**
- vmap the TD loss over `jnp.eye(K)` messages and weight the terms.
- Build o0 and o1 for K messages; the PL code already does this (lines 285–287).
- About 12 lines.

**Cost.** K× listener forward passes in the loss (3–12×). This is acceptable because `update` is mostly rollout.

**Risk.** Low. It reduces to TCHR for a deterministic speaker, so with the learned speaker it is mainly a sanity check.

### R8. OBL-style resimulation (lower priority)

**Idea.**
- Sample the hindsight goal z, then resample a fictitious goal ĝ ~ p(g | m0) from a fixed blueprint speaker. With the
  logged message, this is the Bayesian posterior.
- Train on (o, m0, a, r(·, ĝ)).
- This keeps the logged message and makes the *reward goal* consistent with it in distribution, which is the dual of
  TCHR.

**Why it matters.** For one-shot messages it equals relabeling the reward goal to a posterior draw. With a perfect
speaker it collapses to "none". It is interesting mainly for dialogue, where OBL's fictitious-transition machinery
would regenerate later turns.

**Assessment.** Probably not worth running for the ICML paper. Mention it in related work next to `hu2021obl`.

### Suggested order of runs

R3 and the R4 diagnostics are cheap (about 1 GPU-hour each at K=3). Run them first, then R1 and R2 at K=3, 8 and 12
(attention listener, learned and perfect speakers), then R7 at q=0.75. Keep 32 seeds and the replicate keys of
`run_rep.sh`.

---

## Part 2: Literature, round 4

Legend: **MUST** = must-cite, **NICE** = nice-to-cite, **THREAT** = overlaps the contribution.

### J. Hindsight and replay in multi-agent or communication settings

1. ✔ **Tao, Zhang, Bowman & Zhang (2022).** *A Multi-Agent Approach for Adaptive Finger Cooperation in Learning-based
   In-Hand Manipulation* (Synchronized HER, SHER). arXiv:2210.05767. https://arxiv.org/abs/2210.05767
   - HER for multiple agents, with synchronised sampling so that agents relabel the same segment. Teammates see the
     goal, there is no communication, and no consistency issue is identified.
   - **NICE.** It shows that multi-agent HER exists, but no one analyses relabeling's effect on teammates who condition
     on the goal.
2. ✔ **Gupta, Yakolli & Gautam (2026).** *Early to Share, Late to Save: Synchronisation-Driven Communication Gating in
   Bandwidth-Constrained Cooperative VLN.* arXiv:2607.08504. https://arxiv.org/abs/2607.08504
   - "Hindsight gating" labels communication-critical steps after the fact for a supervised gate. There is no replay or
     goal relabeling.
   - **NICE** (low). It is "hindsight for communication" in a different sense.
3. ✔ (snippet only) **Vanneste et al. (2020).** *Learning to Communicate Using Counterfactual Reasoning* (MACC).
   arXiv:2006.07200. https://arxiv.org/abs/2006.07200
   - Counterfactual reasoning over messages for credit assignment.
   - **NICE.** Relevant to R7 (marginalising over all messages).
4. ✔ (snippet only) **Contextual Counterfactual Credit Assignment for multi-agent LLM collaboration (2026).**
   arXiv:2603.06859. https://arxiv.org/abs/2603.06859
   - Counterfactual replayed branches for credit in LLM teams. It does no goal relabeling.
   - **NICE**, but check the content before citing.
5. Already cited and confirmed again this round: Ahilan & Dayan 2021; Competitive Experience Replay (`liu2019cer`);
   ETHER.

**No threat found.** Several searches ("hindsight relabeling multi-agent communication", "teammate counterfactual
relabel", "instructor follower hindsight co-training") found no paper that relabels goals and regenerates a
co-learner's message, or that reports listeners learning to ignore messages because of relabeling.

### K. Importance weighting and bias in relabeling (needed for the reweight rule)

6. ✔ **Rauber, Ummadisingam, Mutz & Schmidhuber (2019).** *Hindsight Policy Gradients*, ICLR. arXiv:1711.06006.
   https://arxiv.org/abs/1711.06006
   - Importance-samples trajectories across goals. This is the classic precedent for weighting relabeled samples by a
     likelihood ratio.
   - **MUST** if the reweight rule is reported. Our ratio is over the *teammate's* message likelihood, not the agent's
     own actions.
7. ✔ **Zhang & Stadie et al. (2022).** *Understanding Hindsight Goal Relabeling from a Divergence Minimization
   Perspective.* arXiv:2209.13046. https://arxiv.org/abs/2209.13046
   - Relabeling as imitation.
   - **NICE.**
8. ✔ **Bias-Resilient Multi-Step Off-Policy Goal-Conditioned RL (2023).** arXiv:2311.17565
   (https://arxiv.org/abs/2311.17565) and **MHER (2021)**, arXiv:2102.12962 (https://arxiv.org/abs/2102.12962).
   - Off-policy bias of multi-step relabeled returns.
   - **NICE.** Different bias, same "relabeling is not free" theme.

### L. Self-confirming and feedback loops in off-policy RL and self-training

9. ✔ **Fu et al. (2025).** *A Theoretical Perspective: How to Prevent Model Collapse in Self-consuming Training Loops*,
   ICLR 2025. arXiv:2502.18865. https://arxiv.org/abs/2502.18865
   - Even a constant fraction of real data keeps the loop stable.
   - **MUST** (one sentence). It is the generative-model analogue of Lemma 1's (1−ρ)I(G;M) term. Our point is that in
     the communication case the "real" fraction is not enough when the synthetic fraction actively competes (Prop. 1).
10. ✔ **Ferbach, Bertrand, Bose & Gidel (2024).** *Self-Consuming Generative Models with Curated Data Provably Optimize
    Human Preferences*, NeurIPS 2024. arXiv:2407.09499. https://arxiv.org/abs/2407.09499
    - Curation in the loop acts as implicit reward optimisation and amplifies the curator's bias.
    - **NICE.** On-target relabeling is a curator that selects what the listener already reaches.
11. ✔ **Barzilai & Shamir (2025).** Iterative MLE with synthetic data; collapse can be fast even with real data
    present. arXiv:2505.19046. https://arxiv.org/abs/2505.19046
    - **NICE.** Verify the exact title before citing.
12. ✔ **Mandal & Radanović (2025).** *Performative Reinforcement Learning with Linear MDPs*, AISTATS 2025.
    arXiv:2411.05234. https://arxiv.org/abs/2411.05234
    - Builds on Mandal, Triantafyllou & Radanović, *Performative RL*, ICML 2023 (not opened this session).
    - **NICE.** The deployed policy shapes its own training data. The trap is a performative loop inside replay.
13. ✔ **Li, Guevara, Xie & Zhu (2023/2025).** *Self-Confirming Transformer for Belief-Conditioned Adaptation in Offline
    MARL.* arXiv:2310.04579. https://arxiv.org/abs/2310.04579
    - Uses the self-confirming-equilibrium concept in MARL.
    - **NICE.** It supports our use of `fudenberg1993selfconfirming` in an RL venue.
14. ✔ **Ruiz Luyten & van der Schaar (2026).** *The Reasoning-Creativity Trade-off.* arXiv:2601.00747.
    https://arxiv.org/abs/2601.00747
    - Diversity decay in STaR/GRPO loops.
    - **NICE** (low). ✔ **AdaSTaR** (NeurIPS 2025, arXiv:2505.16322) is similar, also low.
15. Not verified this session: Nikishin et al. (2022), *The Primacy Bias in Deep RL*, ICML. Early experience locking in
    a policy is related to the trap's formation-vs-erosion asymmetry. It is well known, but check the citation if it is
    added.

### M. Instruction relabeling follow-ups (HIGhER / ACTRCE line)

16. ✔ **THER / HIGhER (Cideron et al., arXiv:1910.09451)** and ✔ **Röder et al. 2022 (arXiv:2204.04308)** are already
    cited. ✔ **Open-ended instruction relabeling (arXiv:2506.20061)** is already cited as `zhang2025openended`.
    ✔ **VLA hindsight (arXiv:2607.09042)** was in round 1.
    - No 2025–26 follow-up was found that co-trains the instruction generator with the follower under relabeling. The
      gap stands.

### N. LLM multi-agent RL where one model writes hints or plans for another

17. ✔ **Xia, Xu, Yao, McAuley & He (2026).** *Learning to Hint for Reinforcement Learning* (HiLL). arXiv:2604.00698.
    https://arxiv.org/abs/2604.00698
    - Jointly trains a hinter and a reasoner. The hinter's reward favours hints whose signal transfers to the no-hint
      policy. The abstract mentions no relabeling.
    - **MUST.** It is the clearest instance of the "co-trained hint writer" our outlook names, and a natural place for
      the trap: if the reasoner's rollouts were relabeled while keeping the hint, our analysis applies.
    - **Mild THREAT to novelty of the LLM appendix only.** They already worry that hints may not transfer, but their
      mechanism is distribution shift to no-hint test inputs, not relabeling.
18. ✔ **Sundaram et al. (2026).** *Teaching Models to Teach Themselves: Reasoning at the Edge of Learnability* (SOAR),
    ICML 2026 spotlight. arXiv:2601.18778. https://arxiv.org/abs/2601.18778
    - A teacher copy writes problems and is rewarded by the student's improvement.
    - **NICE to MUST** for the outlook paragraph, next to `sun2026selfevolution`.
19. ✔ **Liao, Dong, Xu, Monz & Bian (2026).** *Self-Hinting Language Models Enhance Reinforcement Learning* (SAGE).
    arXiv:2602.03143. https://arxiv.org/abs/2602.03143
    - The model writes its own privileged hints during GRPO; hints are removed at test time.
    - **NICE.** Hints as training-only context. Our trap concerns hints that are present at test time.
20. ✔ (snippet only) **DAHS/BHA (arXiv:2604.07747)**, teacher-synthesised hints that fade out. **NICE** (low).
21. ✔ (snippet only) **CoPlanner (arXiv:2410.20007, 2024)**, a planning agent that gives hints to a reasoning agent.
    **NICE.** ✔ (snippet only) **PilotRL (arXiv:2508.00344)**, **MAGRPO (arXiv:2508.04652)**, **M-GRPO
    (arXiv:2511.13288)**: cooperative LLM MARL with planner and executor. One cluster citation at most.
22. ✔ (snippet only) **ECHO (arXiv:2510.10304)**, a generalisation of HER that edits arbitrary trajectory aspects for LM
    agents.
    - **NICE.** It is single-agent, but it makes "editing more than the goal in hindsight" a known idea. Cite it next to
      TCHR's "edit the teammate's message too".

### O. Emergent-communication evaluation and grounding (2025–26)

23. ✔ **AAMAS 2025 noisy Lewis games (Sardinha & Melo)**, ✔ **"From Grunts to Lexicons" (arXiv:2505.12872)**, which is
    already in round 1, and ✔ **LVLMs and humans ground differently (arXiv:2601.19792)**, which is human–AI grounding.
    - None changes our evaluation story. The intervention tests remain stronger than CIC.
    - **NICE** (low). Optional: one sentence citing the noise-robustness paper next to the q-sweep.
24. ✔ **OBL follow-ups:** off-team belief learning (NeurIPS 2022), *The Convention Gap* (arXiv:2609.11489), and OBL
    beyond Hanabi (RLJ 2026, Paper 18; persistent self-play vs cross-play gaps).
    - **NICE.** The RLJ paper supports our cross-play caveat.

### Threat summary

- I found no direct threat.
- The closest prior work is still Ahilan & Dayan (2021), which is cited.
- Partial overlaps:
  - **HiLL (2026)**: co-trained hinter and reasoner, but no relabeling.
  - **Hindsight Policy Gradients (2019)**: importance weights across goals, which must be cited when the reweight rule
    is reported.
  - **Self-consuming-loop theory (Fu et al. 2025; Ferbach et al. 2024)**: same "real fraction stabilises" structure as
    Lemma 1, in a different setting.

---

## Prioritised action list

1. **Run R3 (tchr_any) and the R4 masking diagnostics** (`dropmsg`, separate-parameter mask, Q-gap logging). Each is
   cheap. Together they turn the unexplained masking failure into a mechanism result. Fix the `cKM`-with-mask counting
   bug first.
2. **Run R2 (belief/QMDP listener)** at K=3, 8 and 12 before a reviewer asks. Then write the "where TCHR is needed"
   paragraph whatever the outcome.
3. **Run R1 (logged-channel TCHR).** If it matches TCHR with the fixed speaker, soften the limitation "needs the
   teammate's current policy".
4. **Report the reweight results** (Section 0). Replace "we have not tested" in Section 4 with the finding that
   reweighting avoids the trap but forfeits the speed-up. Cite Rauber et al. 2019.
5. **Run R7 at q=0.75, ρ=0.8** as a falsification test of Prop. 1 (variance vs expectation). Run R6 only if time
   remains.
6. **Related work: add** HiLL, SOAR and SAGE (LLM hint paragraph), Fu et al. 2025 and Ferbach et al. 2024 (one sentence
   after Lemma 1 or in related work), Hindsight Policy Gradients, and optionally SHER and ECHO.

## Addendum (Dec 2026): factored "belief" listeners — prior work, checked by web search

The belief (QMDP) listener beat TCHR in every round-4 run. Is factoring "decode the goal, then navigate" known?

- **QMDP** — Littman, Cassandra & Kaelbling, *Learning Policies for Partially Observable Environments: Scaling Up*,
  ICML 1995 ✔ (title/venue verified; the QMDP name itself is from the POMDP literature, check the text before citing
  the exact page). Acting rule of the count-based belief listener.
- **Self Other-Modeling** — Raileanu, Denton, Szlam & Fergus, ICML 2018, arXiv:1802.09640 ✔. Infers another agent's hidden
  goal with one's own goal-conditioned policy and acts on the estimate. Goal inference from behaviour, not messages; no
  relabeling.
- **Bayesian Action Decoder** — Foerster et al., ICML 2019, arXiv:1811.01458 ✔. Public beliefs over private information in
  Hanabi from teammates' actions. Belief-based acting under communication, no hindsight.
- **AGILE** — Bahdanau et al., *Learning to Understand Goal Specifications by Modelling Reward*, ICLR 2019,
  arXiv:1806.01946 ✔. Separates "what" (instruction-conditioned reward model) from "how" (policy).
- **GRIF** — Myers et al., *Goal Representations for Instruction Following*, 2023, arXiv:2307.00117 ✔. **Closest
  precedent for the merged design**: one policy conditioned on either an instruction or a goal, with a contrastive loss
  aligning instruction embeddings to goal (state-change) embeddings, and hindsight-relabeled goals training the goal path
  from unlabeled data. Single agent, fixed human-language labels, no co-learning speaker, and not framed as avoiding a
  relabeling failure.
- **MCIL** — Lynch & Sermanet, *Language Conditioned Imitation Learning over Unstructured Data*, 2020,
  arXiv:2005.07648 ✔. Shared latent goal space for hindsight goal images and instructions. Earlier precedent of the same
  idea in imitation learning.
- **ETHER** (already cited) and **Ahilan & Dayan** (already cited) remain the only hindsight + emergent-communication
  works found. Cope & McBurney 2025, *Decoding Communications with Partial Information* ✔ (snippet): listener-side
  decoding of a speaker's grid-location message, no hindsight.

**Assessment.** No paper found that (i) identifies the communication trap or (ii) uses goal-space routing to protect a
message-conditioned learner from hindsight relabeling with a co-learning speaker. The *architecture* of a merged
listener (shared message/goal embedding with alignment, goal path trained with HER) is close to GRIF/MCIL and must be
cited as such; our contribution would be the reason it works here (relabeled samples never pass through the message
path, so Lemma 1's dilution cannot reach the message embedding) and its use with a learned, non-stationary speaker.
QMDP, SOM, BAD, AGILE, GRIF and MCIL should all be cited if the belief/embedding listener enters the paper.
