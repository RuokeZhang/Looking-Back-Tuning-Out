# Continuous actions and speaker ablation (32 seeds)

Continuous speaker-listener (`her_sl_cont.py`; TD3 listener, continuous message vectors learned from scratch):
| | no HER | naive | consistent |
|---|---|---|---|
| sparse success | 0.850 ± .035 | 0.356 ± .006 | **0.989 ± .002** |
| sparse msg-use (success gap) | 0.561 | 0.014 | 0.656 |
| sparse AUC (return) | −34.8 | −49.0 | **−19.9** |
| dense return | −14.92 ± .29 | −35.12 ± .62 | **−13.51 ± .12** |
Sanity check: TD3 listener with oracle one-hot messages reaches −14.5 in 3e6 steps (scripted oracle −14.9).

Speaker-design ablation (sparse S–L, r=.8): without positive signalling, or with a JaxMARL-style TD speaker, the
speaker maps 3 goals to 1.2–1.8 distinct messages and consistent ≈ naive in success (0.328 vs 0.326; 0.317 vs 0.330),
though consistent keeps more message use. Precondition: a protocol must be able to form.

# Scale-up (32 seeds; `scale_up.sh`, log in results/scale_up.log)

| task / reward / ratio | no HER | naive HER | consistent HER |
|---|---|---|---|
| S–L sparse success, r=.8 | 0.248 ± .027 | 0.331 ± .003 | **0.504 ± .024** |
| S–L sparse success, r=.5 | 0.222 ± .023 | 0.336 ± .003 | **0.477 ± .025** |
| S–L sparse success, r=.2 | 0.223 ± .023 | 0.265 ± .019 | **0.376 ± .021** |
| S–L dense return, r=.8 | **−17.25 ± .11** | −36.26 ± .56 | −19.51 ± .24 |
| S–L dense return, r=.5 | **−17.19** | −17.54 | −18.45 |
| S–L dense return, r=.2 | −17.34 | **−17.28** | −17.53 |
| Ref sparse both-success, r=.8 | 0.056 ± .008 | 0.085 ± .005 | **0.119 ± .009** |
| Ref sparse both-success, r=.5 | 0.052 | 0.053 | **0.137 ± .016** |
| Ref dense return, r=.8 | −48.07 ± .54 | −51.48 ± .12 | **−31.16 ± 1.25** |
| Ref dense return, r=.5 | −48.07 | −51.60 | **−25.95 ± .99** |

Message use (true minus shuffled) follows the same ordering everywhere: naive drives it towards 0 at high ratio.
Honest exception: on dense speaker–listener (a task no-HER already solves near the oracle) consistent HER only
avoids the damage that naive HER does at r=.8 and does not improve on no-HER.

## Joint act: hold the door (`her_door.py`, sparse, 32 seeds)
| | no HER | naive | consistent |
|---|---|---|---|
| joint-act success (true key) | 0.185 ± .023 | 0.170 ± .025 | **0.275 ± .021** |
| joint-act steps / episode | 2.10 | 1.86 | **3.27** |
| msg-use | 0.084 | 0.034 | **0.140** |
| training episodes with a true-key joint act | 0.062 | 0.069 | **0.099** |
At 8 seeds the same comparison was inconclusive (±.04–.06); use 32.

## Abandoned: custom "keyed rendezvous" env (`collab.py`)
Scripted agents solve it (oracle 1.00, blind walker 0.16), but our learner learned nothing goal-directed there, even
for the helper with own-distance reward (final distance ≈ random). Unresolved bug in that env/learner; replaced by
the door task built on the verified JaxMARL speaker–listener. Not used in the paper.

# Update (diagnosis day): GO

## What was missing
1. **Protocol emergence.** With the speaker trained only through the joint TD target, its goal→message map stayed
   non-injective (1.0–1.75 distinct messages for 3 goals), so no protocol existed for relabeling to preserve or corrupt.
   Fix (applied identically to every method): one message per episode, learned by *grounded* hindsight regression on
   what the goal-blind partner did, plus the standard positive-signalling bias (Eccles et al. 2019, weight .1).
   Result: 3/3 distinct messages in all runs.
2. **Credit in the reference task.** Its per-agent reward is mostly the partner's distance. Independent learners did
   not learn to move even with oracle messages (−54); with own-distance reward they reached −16.1 (oracle −16.0),
   which confirms the pipeline works. Movement therefore uses VDN, like the official baseline.

## Main results (8 seeds, 1e7 steps, JaxMARL hyperparameters; `her_sl.py`, `her_ref.py`)
Speaker–listener (`--mixer iql --speaker bandit --ps .1`):
| | no HER | naive HER | consistent HER |
|---|---|---|---|
| sparse, on-target relabel: success | 0.170 | 0.326 | **0.448 ± 0.036** |
| sparse: msg-use (success gap) | 0.107 | 0.001 | **0.259** |
| dense (original reward): return | −17.20 | −37.34 | **−19.08** |
| dense: msg-use (return gap) | 26.6 | 7.6 | **26.5** |

Reference, two-way (`--mixer vdn --ps .1`):
| | no HER | naive HER | consistent HER |
|---|---|---|---|
| dense (original reward): return | −47.58 | −51.28 | **−29.58 ± 2.33** |
| dense: msg-use | 1.00 | −0.03 | **11.45** |
| sparse, on-target: success (both) | 0.076 | 0.064 | **0.144 ± 0.033** |
| sparse: msg-use | 0.064 | 0.006 | **0.113** |

References: speaker–listener oracle −14.9, blind −31.0, official PQN −33.5, official VDN −71.4. Reference task oracle −16.0, blind −35.0, official PQN −41.8, official VDN −54.5.

Caveat for the paper: the gains over the *official* numbers combine our speaker design (grounded + positive
signalling) with consistent relabeling. The fair comparison for the relabeling claim is within each table row
(same learner, only the relabeling rule changes).

## Still to do
More seeds (≥32), relabel-ratio sweep, continuous actions (MPE CONTINUOUS_ACT), the collaboration-only task, and an
ablation of the speaker design without HER and with official-style speakers.

---

# JaxMARL port: MPE_simple_speaker_listener_v4 (status 2026-12-01 evening)

All runs: 1e7 env steps, 8 seeds, JaxMARL hyperparameters from `vdn_ff_mpe.yaml`, RTX 5090.
Return = JaxMARL convention (2 × episode sum of reward). Success = listener within 0.1 of goal at the last step.
"msg-use" = return/success with the true message minus with a message shuffled across episodes.

## Official baselines (unchanged code; `official/`, only change: scan returns metrics)
| | return |
|---|---|
| VDN-FF (official config, linear Q) | −71.38 ± 1.89 |
| PQN-VDN-FF (official, "most performant") | −33.53 ± 0.33 |

## Reference policies (`refs_sl.py`)
| oracle listener (knows goal) | −14.92, success 1.00 |
|---|---|
| message-blind (to landmark centroid) | −31.03, success 0.015 |
| static | −67.17, success 0.007 |

So neither official baseline learns to communicate (VDN ≈ static, PQN ≈ blind).

## Our episode-buffer reimplementation
* Reproduction: VDN, linear Q, no HER: −70.36 ± 0.67 (official −71.38 ± 1.89).
* VDN, 2 hidden layers, dense reward, no HER: −28.3 to −28.8, **msg-use 9.3 ± 1.5** → communication emerges.
* Dense reward, HER ratio .8 (VDN or IQL): naive, consistent, split all ≈ −43 to −45 and **msg-use 0.00**. HER destroys communication in all variants. At ratio .2: all ≈ −32 to −33, msg-use ≈ 1.2–1.3.
* Sparse reward (IQL, ratio .8): none 0.04 success; naive 0.32 (msg-use 0.000); consistent 0.30 (msg-use 0.065); split 0.32 (msg-use 0.071). The fix preserves *some* message use, which naive kills, but success is equal at ≈ 1/3 (commit-to-one-landmark level).

## Interpretation so far
* The mechanism partly replicates: naive relabeling reliably zeroes message use; the consistent/split variants keep a small, significant amount.
* It does **not** yet produce a performance gain on this benchmark, and in the dense-reward original task HER of any kind hurts.
* The benchmark's bottleneck is protocol *emergence* under Q-learning (the official baselines don't communicate at all), which differs from the grid pilot, where the protocol emerged without HER (0.82 success).
