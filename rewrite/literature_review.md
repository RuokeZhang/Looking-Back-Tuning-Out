# Literature review for the *Walking With Others* rewrite

Date: 2026-12-01. 56 papers in 6 groups. For each paper: what it does, and what it means for this project.
Papers marked ✔ were checked against a web source during this review. The others are standard references whose details I am confident in. Check them against `refs.bib` before submission anyway.

---

## 0. Summary: where the current draft rebuilds existing work

| Component of the current draft | Existing result that already covers it |
|---|---|
| Thm 1: Taylor lower bound with an L-Lipschitz Hessian, the cubic remainder `Lη³‖D‖³/6` | The standard cubic-regularization bound (Nesterov & Polyak 2006). Use it as a lemma, not a theorem. |
| Thm 2: choose a coupling at fixed marginals, a transport LP over pairs | Choosing *which examples share a step* at fixed exposure is the example-ordering and minibatch-diversification problem: herding/GraB (Lu et al. 2022 ✔), DPP minibatches (Zhang et al. 2017 ✔), stratified sampling. The multi-marginal OT view comes from Pass (2015). |
| §4.7 identity `Γ(P)=μᵀHμ+tr(HΣ_P)` | The SGD noise–curvature alignment indicator `tr(HΣ)` from Zhu et al. 2019 ✔, plus implicit SGD regularization (Smith et al. 2021). With μ fixed, the coupling can only reshape Σ, so this is noise shaping. |
| Pairs that help together but not alone | Second-order *group* influence functions (Basu, You & Feizi 2020 ✔), and cross-term interactions in n-player differentiable games (Balduzzi et al. 2018). |
| Escaping the docking saddle with structured noise | Perturbed GD and CNC (Jin et al. 2017; Daneshmand et al. 2018), plus Zhu et al. 2019. |
| Hoeffding/Bernstein audit before adopting an update | High-confidence policy improvement (Thomas et al. 2015) and SPIBB (Laroche et al. 2019). |
| Meta-learned "teacher" for pairings (App. E) | Learning to Teach (Fan et al. 2018), ERO (Zha et al. 2019 ✔), L2RW (Ren et al. 2018 ✔), Meta-Weight-Net, DataRater (2025 ✔). |
| "Gain shrinks as 1/B when B independent pairs are averaged" | Gradient diversity (Yin et al. 2018 ✔) and the standard variance-of-the-mean result. |
| Two-stage coverage probabilities | Coupon-collector and inclusion–exclusion arithmetic. Keep it, but don't present it as a contribution. |

**What is not covered by prior work.** (i) No paper we found *meta-learns the hindsight relabeling distribution itself* by optimizing improvement on the original goal. HFR computes a relabeling distribution analytically. ERO/DataRater learn replay or data weights, but not hindsight goals. (ii) No paper we found analyzes when the meta-learning signal for relabeling exists: near the stationary points and sparse-reward plateaus where HER is needed, the *true-return* meta-gradient is zero to first order. The draft's 0/192 learned-critic result and its 524,288-seed audit are evidence of exactly this. (iii) No paper we found treats relabeled goals as *players* in a shared-parameter game, connecting HER's cross-goal terms to opponent shaping (LOLA).

---

## 1. Hindsight relabeling and goal selection

1. **Kaelbling (1993), *Learning to Achieve Goals*, IJCAI.** Learns all goals from one stream of experience. This is where goal relabeling comes from.
2. **Schaul et al. (2015), *Universal Value Function Approximators*, ICML.** Q(s,a,g) with shared parameters. This shared-parameter structure is what makes goals interact.
3. **Andrychowicz et al. (2017), *Hindsight Experience Replay*, NeurIPS.** The future/final/episode relabeling strategies with a fixed ratio (k=4, so 80%). The ratio and strategy are hyperparameters, which leaves room to learn them.
4. **Rauber et al. (2019), *Hindsight Policy Gradients*, ICLR.** Importance-weighted relabeling for on-policy PG. An unbiased alternative to sampling choices.
5. **Zhao & Tresp (2018), *Energy-Based Hindsight Experience Prioritization*, CoRL.** Prioritizes trajectories by physical energy. A hand-crafted per-trajectory score.
6. **Zhao, Sun & Tresp (2019), *Maximum Entropy-Regularized Multi-Goal RL* (MEP), ICML** ✔. Prioritizes rare achieved goals to flatten the goal distribution. A per-sample score.
7. **Fang et al. (2019), *Curriculum-guided HER* (CHER), NeurIPS.** Selects relabel goals by proximity and diversity, with a curriculum weight. A hand-crafted, set-level (diversity) selection that already exists.
8. **Ren et al. (2019), *Exploration via Hindsight Goal Generation* (HGG), NeurIPS** ✔. Generates intermediate goals with a Wasserstein-barycenter bound on the original goal's value. The closest "optimize the original goal" relabeler, but it shapes *exploration goals*, not training labels.
9. **Pitis et al. (2020), *Maximum Entropy Gain Exploration* (MEGA), ICML.** Chooses behavior goals in low-density regions. Same per-goal scoring family.
10. **Eysenbach et al. (2020), *Rewriting History with Inverse RL* (HIPI), NeurIPS** ✔. Shows relabeling is inverse RL: the optimal relabel distribution is a posterior over tasks. The principled baseline any learned relabeler must beat.
11. **Li, Pinto & Abbeel (2020), *Generalized Hindsight*, NeurIPS.** Relabels with the task the trajectory is best for, using approximate IRL. An analytic per-trajectory relabeler.
12. **Packer, Abbeel & Gonzalez (2021), *Hindsight Task Relabelling* (HTR)** ✔. Relabeling inside meta-RL (PEARL).
13. **Wan, Peng & Gangwani (2022), *Hindsight Foresight Relabeling* (HFR), ICLR** ✔. Builds a relabeling distribution from a "foresight" utility per task. The closest prior work to a learned relabel distribution, but it is computed, not meta-learned, and per-sample.
14. **Schramm et al. (2023), *USHER*, CoRL.** Corrects HER's bias in stochastic environments. Bias is a second reason (besides signal) to care what the relabel distribution is.
15. **Zheng et al. (2024), *How Does Goal Relabeling Improve Sample Efficiency?*, ICML.** A theory of relabeling as hypothesis-space pruning.
16. **Chuck et al. (2025), *Null Counterfactual Factor Interactions* (HInt), ICLR.** Selects relabels with inferred interactions.
17. **Ghosh et al. (2021), *Learning to Reach Goals via Iterated Supervised Learning* (GCSL), ICLR.** Relabeling as supervised learning, so relabel choice becomes data selection.
18. **Eysenbach et al. (2022), *Contrastive Learning as Goal-Conditioned RL*, NeurIPS.** Relabeling turned into contrastive positives.
19. **Bortkiewicz et al. (2025), *Accelerating GCRL Algorithms and Research* (JaxGCRL), ICLR** ✔. GPU-vectorized GCRL. Makes meta-learning over full training runs affordable.
20. **Park et al. (2025), *OGBench*, ICLR.** Standard offline GCRL tasks for held-out evaluation.
21. ***GCHR: Goal-Conditioned Hindsight Regularization* (2025), arXiv:2508.06108** ✔ (authors still to be added to the bib). Reports robustness to the relabel ratio, which cautions that ratio tuning may have little headroom on some tasks.

## 2. Replay prioritization and learned replay

22. **Schaul et al. (2016), *Prioritized Experience Replay*, ICLR.** TD-error priority. The canonical per-sample replay score.
23. **Zha et al. (2019), *Experience Replay Optimization* (ERO), IJCAI** ✔. A replay policy trained with REINFORCE on the agent's return improvement. *This is the meta-learned replay teacher already*; the rewrite must cite it and differ from it (by learning hindsight *goals* and by using a bootstrapped meta-target).
24. **Horgan et al. (2018), *Distributed Prioritized Experience Replay* (Ape-X), ICLR.** Many actors share one replay. A multi-agent data-sharing baseline.
25. **Liu et al. (2019), *Competitive Experience Replay* (CER), ICLR** ✔. Two agents relabel each other's rewards, a multi-agent hindsight curriculum. The closest multi-agent HER prior.
26. **Fujimoto et al. (2018), *TD3*, ICML;** and **Lillicrap et al. (2016), *DDPG*, ICLR.** The base learners.

## 3. Meta-learned data selection, teaching and curricula

27. **Fan et al. (2018), *Learning to Teach*, ICLR.** A teacher policy picks the student's data with an RL reward from student progress. The App. E teacher is this.
28. **Ren et al. (2018), *Learning to Reweight Examples*, ICML** ✔. A one-step lookahead meta-gradient on example weights against a clean validation loss. Its signal is `⟨∇L_val, ∇L_i⟩`, which vanishes at a stationary point of L_val. *This is the key weakness to formalize.*
29. **Shu et al. (2019), *Meta-Weight-Net*, NeurIPS.** An amortized per-sample weighting network.
30. **Calian et al. (2025), *DataRater*** ✔. Meta-learns per-example data value with meta-gradients over unrolled training.
31. **Wu, Ren, Liao & Grosse (2018), *Short-Horizon Bias in Stochastic Meta-Optimization*, ICLR** ✔. One-step meta-objectives are biased. Any one-step teacher (including the draft's) inherits this.
32. **Xu, van Hasselt & Silver (2018), *Meta-Gradient RL*, NeurIPS** ✔. Online meta-gradients on RL hyperparameters (γ, λ). The template for learning HER's ratio online.
33. **Flennerhag et al. (2022), *Bootstrapped Meta-Learning*, ICLR (outstanding paper)** ✔. A meta-target bootstrapped from the learner's own future. *The tool for plateaus, where the true-return meta-gradient vanishes.*
34. **Oh et al. (2020), *Discovering RL Algorithms* (LPG), NeurIPS** ✔. A meta-learned update rule that transfers from toy environments.
35. **Lu et al. (2022), *Discovered Policy Optimisation* (LPO), NeurIPS** ✔. A meta-learned drift function.
36. **Goldie et al. (2024), *Can Learned Optimization Make RL Less Difficult?* (OPEN), NeurIPS** ✔. A learned optimizer for RL. Meta-learning across environments is now practical on GPUs.
37. **Goldie et al. (2025), *How Should We Meta-Learn RL Algorithms?*** ✔. Compares meta-learning methods (ES vs. gradients vs. distillation). Use it to choose the teacher's meta-optimizer.
38. **Matiisen et al. (2019), *Teacher–Student Curriculum Learning*, IEEE TNNLS.** A bandit teacher rewarded by learning progress.
39. **Portelas et al. (2019), *ALP-GMM*, CoRL** ✔. A learning-progress teacher over task parameters.
40. **Florensa et al. (2018), *Goal GAN*, ICML.** Generates goals of intermediate difficulty.
41. **Sukhbaatar et al. (2018), *Asymmetric Self-Play*, ICLR.** Two agents set goals for each other. A multi-agent goal curriculum.
42. **Dennis et al. (2020), *PAIRED*, NeurIPS** ✔ and **Jiang et al. (2021), *Prioritized Level Replay* / *Replay-Guided Adversarial Environment Design*, ICML/NeurIPS** ✔. Teacher–student–antagonist games. PLR shows that *replay selection* can be the teacher's action.

## 4. Multi-agent learning, teaching and opponent shaping

43. **Foerster et al. (2018), *LOLA*, AAMAS** ✔. Differentiates through the other player's update. The shaping term is a cross-Hessian product, the same algebra as the draft's `a_iᵀHb_j`.
44. **Letcher et al. (2019), *Stable Opponent Shaping (SOS)*, ICLR.** Fixes LOLA's instability.
45. **Balduzzi et al. (2018), *The Mechanics of n-Player Differentiable Games*, ICML.** Splits the game Jacobian into potential and Hamiltonian parts. With shared parameters, goals are players whose joint dynamics this decomposition describes.
46. **Lu et al. (2022), *Model-Free Opponent Shaping* (M-FOS), ICML** ✔. A meta-learned shaper that needs no higher derivatives. The template for a teacher that shapes a learner over long horizons.
47. **Omidshafiei et al. (2019), *Learning to Teach in Cooperative MARL* (LeCTR), AAAI** ✔. Agents learn when and what to advise, rewarded by the student's learning progress.
48. **Gerstgrasser, Danino & Keren (2023), *Selectively Sharing Experiences Improves MARL* (SUPER), NeurIPS** ✔. Sharing a few high-TD-error transitions beats sharing all. Selective cross-agent replay already exists.
49. **Jaderberg et al. (2017), *Population Based Training*.** A population meta-optimizer over hyperparameters, a cheap baseline for a learned relabel ratio.

## 5. Batch composition, ordering and curvature

50. **Zhang, Kjellström & Mandt (2017), *DPP for Mini-Batch Diversification*, UAI** ✔. A joint (non-product) batch law with fixed marginals is possible and lowers variance.
51. **Lu, Guo & De Sa (2022), *GraB*, NeurIPS** ✔. Choosing the *permutation* (fixed exposure) by gradient balancing provably beats random reshuffling. This is the same move as the draft's fixed-marginal coupling.
52. **Yin et al. (2018), *Gradient Diversity*, AISTATS** ✔. Batch-size scaling depends on the dissimilarity of gradients.
53. **Zhu et al. (2019), *The Anisotropic Noise in SGD*, ICML** ✔. Escape rate ∝ tr(HΣ). The draft's §4.7 identity.
54. **Smith et al. (2021), *On the Origin of Implicit Regularization in SGD*, ICLR.** The batch-composition term in the modified loss.
55. **Jin et al. (2017), *How to Escape Saddle Points Efficiently*, ICML;** **Daneshmand et al. (2018), *Escaping Saddles with Stochastic Gradients*, ICML;** **Nesterov & Polyak (2006), *Cubic Regularization of Newton's Method*, Math. Prog.**
56. **Koh & Liang (2017), *Influence Functions*, ICML;** **Basu, You & Feizi (2020), *Second-Order Group Influence Functions*, ICML** ✔. Pairwise data interactions at second order. **Yu et al. (2020), *Gradient Surgery for Multi-Task Learning* (PCGrad), NeurIPS.** Cross-task gradient conflict. **Thomas et al. (2015), *High-Confidence Policy Improvement*, ICML;** **Laroche et al. (2019), *SPIBB*, ICML.** Safe adoption tests.

---

## 6. Takeaways for the rewrite

1. **Shrink or drop the fixed-marginal coupling theory.** Cite GraB, DPP and Zhu et al. for it, and keep at most one proposition that makes the HER-specific point.
2. **The open gap is *learning the hindsight distribution* and *where the learning signal comes from*.** Every learned replay or data teacher (ERO, L2RW, DataRater, the draft's App. E) is rewarded by the student's improvement on the target objective. Near stationary points and on sparse-reward plateaus, where HER is needed, that reward is zero at first order (saddle) or at every order (flat plateau). The draft's empirical history (0/192 decisions, audits needing 10⁵–10⁶ seeds) measures this signal-to-noise problem directly.
3. **Bootstrapped meta-targets (Flennerhag et al.) and learned witness critics are the existing tools that address it.** Nobody has applied them to hindsight relabeling.
4. **The multi-agent lens (LOLA, Balduzzi, LeCTR, SUPER, CER) gives the vocabulary.** Relabeled goals are co-players sharing parameters, and the teacher shapes their interaction. Use this framing in the paper, but test only one claim.
