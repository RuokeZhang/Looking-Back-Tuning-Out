# Literature update (2023–2026) for the interacting-agents rewrite

This replaces the stale parts of `literature_review.md` for the new claim (`proposal_v2.md`). ✔ = checked against a web source in this session.

## A. Hindsight relabeling, recent work
1. **Schramm et al. (2023), USHER, CoRL.** HER is biased when the *environment* is stochastic. Our bias has the same structure, with *other agents* as the goal-dependent part of the environment.
2. **Zheng et al. (2024), How Does Goal Relabeling Improve Sample Efficiency?, ICML.** Theory for single-agent relabeling.
3. **Chuck et al. (2025), HInt, ICLR** ✔. Relabels with goals tied to objects the agent interacted with (a null-counterfactual test). This is "which goals are valid for this agent", but single-agent and about objects.
4. **GCHR (2025), arXiv:2508.06108** ✔. Hindsight regularization. Single agent.
5. **Hindsight relabeling for VLA RL (2026), arXiv:2607.09042** ✔. Notes the bias is small when g and g′ induce similar action distributions. That is the single-agent counterpart of our consistency condition.
6. **Spinning Straw into Gold: relabeling LLM agent trajectories in hindsight (2026), arXiv:2607.04235** ✔. Hindsight for LLM agents. Single agent.

## B. Instruction relabeling, the language version of a "speaker"
7. **Zhang et al. (2023), Hindsight Instruction Relabeling (HIR), ICML** ✔. Relabels the instruction to match what the model did.
8. **Zhang et al. (2025), Learning Instruction-Following Policies through Open-Ended Instruction Relabeling, arXiv:2506.20061** ✔. A pretrained LLM writes hindsight instructions.
9. **Zhang et al. (2025), Replay Failures as Successes (HiR), arXiv:2512.23457** ✔. Select-then-rewrite replay for multi-constraint instructions.
   → All three use an *external* relabeler of a single policy's instruction. In our setting the instruction comes from a *learning teammate*, and the consistent relabel comes from that teammate's own current policy.

## C. Emergent communication meets hindsight
10. **Denamganaï et al. (2023), ETHER: Aligning Emergent Communication for Hindsight Experience Replay, arXiv:2307.15494** ✔. Uses a referential game to learn a language *for* HER's goal representation (single acting agent). Different direction: language serves relabeling there, while here relabeling has to serve the language.
11. **Ahilan & Dayan (2021), Correcting Experience Replay for Multi-Agent Communication, ICLR spotlight** ✔. Regenerates replayed messages under the speaker's *current* policy to fix staleness. HER appears only in their related work; they never relabel goals. This is the closest prior work. Our contribution is to show that goal relabeling *creates* a much larger inconsistency than staleness, to fix it by regenerating under the *relabeled goal*, and to restrict relabels to goals the speaker can express.
12. **Recent emergent-communication sample-efficiency work.** CORAL (IJCAI 2026, causal-influence loss) ✔; SCALE-COMM (arXiv:2605.27532, decoupled latent messages) ✔; "From Grunts to Grammar" (2025, arXiv:2505.12872) ✔; embodied world models vs. emergent communication (arXiv:2508.02912) ✔, which reports that emergent protocols need high sample complexity because credit for messages is sparse. Hindsight is the standard fix for sparse credit, and these works don't use it.
13. **Classic anchors (keep):** Foerster et al. (2016) RIAL/DIAL; Lowe et al. (2017) MADDPG with speaker–listener tasks; Lazaridou & Baroni (2020) survey; Eccles et al. (2019) inductive biases for communication.

## D. Goal-conditioned multi-agent RL
14. **Nimonkar, Shah, Ji & Eysenbach (2025), Self-Supervised Goal-Reaching Results in Multi-Agent Cooperation and Exploration (ICRL), arXiv:2509.10656** ✔. Independent contrastive RL with future-state relabeling for multi-agent teams. Its relabeling ignores that teammates condition on the shared goal.
15. **Contrastive PPO (2026), arXiv:2605.13554** ✔. On-policy successor of ICRL.
16. **CHARM (2026), MDPI Appl. Sci.** ✔. Team-level HER for cooperative MARL. **MAGSAC (2026), Drones** ✔. Hindsight for multi-UAV.
17. **Rutherford et al. (2024), JaxMARL, NeurIPS D&B.** GPU MARL environments, including MPE speaker–listener.

## E. Interacting learners and partner modeling
18. **Duque, Aghajohari et al. (2025), Advantage Alignment, ICLR oral** ✔. Opponent shaping unified as advantage alignment.
19. **Partner Modelling Emerges in Recurrent Agents (But Only When It Matters), 2025, arXiv:2505.17323** ✔.
20. **Gerstgrasser et al. (2023), SUPER, NeurIPS** ✔. Selective experience sharing.
21. **Ad hoc teamwork with in-context RL (2026), arXiv:2605.24423** ✔; **Zero-shot coordination with GPI (2025), arXiv:2510.16187** ✔.

## Positioning in one paragraph
Hindsight relabeling is justified by one assumption: nothing in the world depends on the goal except the reward. Recent work has relaxed the *stochastic-environment* part of that assumption (USHER, VLA hindsight) and has applied relabeling to teams (ICRL, CHARM) and to instructions (HIR, HiR). Nobody has addressed the case where **another learning agent conditions on the goal**: a speaker, an instructor, a teammate reading the shared goal. That case is now the default in goal-conditioned MARL and in instructor–follower LLM systems. The communication-correction paper is the closest prior work, but it fixes staleness, not relabeling.
