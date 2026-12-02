# Literature update, round 3 (Dec 2026): communication evaluation, cross-play, LLM teacher–student

Adds to `literature_update_2023_2026.md`. ✔ = abstract or summary seen through a web search in this session. Details
not yet checked against full text are marked "check".

## E. Is it really communication? Evaluation by intervention
1. **Lowe et al. (2019), On the Pitfalls of Measuring Emergent Communication, AAMAS** ✔ (already cited). Splits positive
   signalling from positive listening and defines causal influence of communication (CIC). Our "message use" is a
   shuffle-based CIC. The new counterfactual-instruction and mid-episode-swap tests (`her_slk.py`, `intervene`) are a
   stronger, goal-directed form: they ask whether the listener goes where the message says, not only whether
   behaviour changes.
2. **Jaques et al. (2019), Social Influence as Intrinsic Motivation, ICML.** CIC as a reward. Classic anchor.
3. **Eccles et al. (2019), Biases for Emergent Communication** ✔ (already cited). Positive-signalling and
   positive-listening auxiliary losses. Our speaker uses the signalling one; the listening loss is a natural extra
   ablation against TCHR (does a listening bias alone escape the trap?).
4. **AAMAS 2025 doctoral paper (p2971)** ✔. Argues CIC oversimplifies positive listening because it only measures direct
   message–action correlation. Supports reporting the intervention tests in addition to message use.
5. **Peters et al. (2024), A Survey on Emergent Language, arXiv:2409.02645** ✔. 181 papers, a taxonomy of evaluation
   methods. Useful for placing our metrics.

## F. Handshakes, conventions and cross-play
6. **Hu et al. (2020), Other-Play, ICML.** Zero-shot coordination; arbitrary symmetric conventions break across
   independently trained partners. Classic anchor for "handshakes".
7. **Bullard et al. (2020), Exploring Zero-Shot Emergent Communication in Embodied Multi-Agent Populations,
   arXiv:2010.15896** ✔ and **Quasi-Equivalence Discovery for Zero-Shot Emergent Communication, arXiv:2103.08067** ✔.
   Learned protocols transfer poorly to new partners.
8. **Cope & Schoots (2024), Learning to Communicate with Strangers (ECAI, FAIA240918)** ✔. Self-play protocols are
   brittle with new partners; proposes channel randomisation.
9. **Chauhan & Bera (2026), Emergence, Not Bandwidth: Physical Coupling and the Limits of Learned Multi-Agent
   Communication, arXiv:2609.34373** ✔. The gap between learned and engineered senders comes from learning, not channel
   capacity. Learned senders fail where an engineered sender with the same alphabet succeeds. Cross-play falls from
   0.98 to 0.14. **Closest in spirit to our trap claim**, but no hindsight. Cite, and note that our perfect-speaker
   experiments isolate the listener side of the same gap.
10. **Cultural evolution and conventions, arXiv:2611.00006** ✔ and **TACL 2026 convention paper** ✔. Population-level
    convention formation. Relevant if we add a population or cross-play experiment.

→ For us: a cross-play test (speaker of seed i with listener of seed j) separates *referential* protocols from seed-
specific conventions. It applies only to the learned speaker; with the fixed speaker, cross-play equals self-play
by construction.

## G. Sample efficiency and grounding of emergent communication
11. **Lin et al. (2023), On the Role of Emergent Communication for Social Learning in MARL, arXiv:2302.14276** ✔.
    Input-grounding losses improve sample efficiency but can satisfy their objective without finding a task-useful
    space; proposes a contrastive critic. Relevant to "auxiliary grounding" as an alternative remedy.
12. **RLJ 2026 Paper 55** ✔ (compact communication; multi-round communication improves sample efficiency — check),
    **Differentiable discrete communication learning, arXiv:2511.01554** (check).

## H. Hindsight and relabeling, new since round 2
13. **On Preference Coverage Collapse from Hindsight Relabeling in Multi-Objective RL, arXiv:2609.26918** ✔. Repeated
    relabeling collapses the critic's coverage onto the region the agent already visits. **Same structure as our
    concentration effect** (TCHR's relabeled goals concentrate on landmarks the listener already reaches, the
    q=0.75, ρ=0.8 failure). Must cite; a single-agent analogue of the self-confirming loop.
14. **Hindsight Supervised Learning, ICLR 2026** ✔ (an LLM relabels agent trajectories with all achieved goals);
    **AgentHER, arXiv:2603.21357** ✔; **Bellman-consistent trajectory RL for LLM arithmetic, arXiv:2610.21060** ✔
    (hindsight goal relabeling for multi-step math). All single-agent.

## I. LLM teacher–student with privileged information (the LLM extension)
The mapping: teacher = speaker (sees the solution, i.e. the goal), student = listener (sees the problem and the
hint), hindsight = rewriting the hint or target to match what the student produced.
15. **Privileged, but Biased: How PI-Conditioned Teachers Break Self-Distillation, NeurIPS 2026, arXiv:2608.04794** ✔.
    PI-conditioned teachers pull targets towards one reference trajectory; SDPO/OPSD gains vanish on hard tasks.
    Closest LLM-side neighbour; their failure is a bias in the teacher's targets, ours a loss of information in the
    student's replay. Distinguish carefully.
16. **H²SD: Hybrid Hindsight Self-Distillation, arXiv:2607.18955** ✔. A stronger LLM writes hints; a frozen
    hint-conditioned copy of the policy teaches. The hint writer is fixed, not co-trained.
17. **On-policy self-evolution (OPSE), arXiv:2612.00577** ✔. The model writes problems *and* privileged hints, and the hint
    synthesiser is rewarded by student outcomes. **A co-trained hint writer: the setting where the trap should
    appear.** Check whether they relabel.
18. **Self-Distilled Reasoner (arXiv:2601.18734)** ✔, **Privileged Tutoring Distillation (arXiv:2606.07000)** ✔,
    **Rethinking PI in OPSD (arXiv:2608.18271)** ✔, **What does PI add to OPSD (arXiv:2609.20612)** ✔, **Predicting PI
    effectiveness (arXiv:2610.22512)** ✔, **Privileged Information Distillation for LMs (ICLR 2026)** ✔. Background on
    PI in LLM RL.
19. **Multi-agent LLM RL:** survey arXiv:2605.02801 ✔; MAPoRL (ACL 2025), MARFT, MAE (proposer–solver–judge), SAGE,
    MARTI (ICLR 2026), MALT (all check). Co-evolving proposer/solver systems are where a "teammate mediates the goal"
    structure arises in LLM training.

## What to do with this
- Related work: add F (cross-play) and I (LLM PI), and cite #9, #13 and #15 explicitly as the nearest neighbours.
- Experiments: (a) counterfactual and mid-swap intervention tests, now implemented; (b) cross-play for learned
  speakers; (c) a positive-listening-bias ablation (#3) against TCHR.
- LLM pilot: a math dataset with a co-trained hint writer that sees the solution and a student that sees the problem
  and hint, trained with hindsight hint rewriting. Prediction: standard hindsight (keep the hint, relabel the target
  to the student's answer) teaches the student to ignore hints; regenerating the hint for the relabeled target
  (TCHR) does not.
