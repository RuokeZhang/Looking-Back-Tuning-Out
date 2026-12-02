# Ontology of findings: hindsight relabeling with a goal-blind listener

Status as of 2026-12-02. **R** = replicated (3 independent runs × 32 seeds), **1** = one run of 32 seeds,
**8s** = one screen of 8 seeds (indicative only). Numbers are final sparse-reward success unless marked AUC (success
averaged over training, a speed measure). Data: `jaxmarl_her/results/`; paper: `paper/main.tex`.

---

## 1. Entities

### 1.1 Agents and signals
| Symbol | Entity | Notes |
|---|---|---|
| speaker | sees goal `G`, emits message `M ~ π_s(·∣G)` | learned (hindsight regression + positive signalling) or fixed channel with reliability `q` |
| listener | goal-blind; acts on observation `o` and `M` | MLP or attention-over-landmarks Q-learner; TD3 for continuous messages |
| `G` | original goal of an episode | |
| `Z` | hindsight goal: first task goal reached after `t` (on-target) | |
| `K` | reward goal of a replayed sample (`G`, or `Z` if relabeled) | |
| `B` | relabel indicator, `Pr(B=1)=ρ` | realised fraction can differ from nominal `ρ` |

### 1.2 Information quantities (replay diagnostics)
| Quantity | Meaning |
|---|---|
| `I(G;M)` | speaker's channel |
| `I(K;M)` | what replay teaches the listener about messages |
| `I(Z;M)` | whether the listener's outcomes depend on messages (grounding) |
| message use | performance drop when messages are shuffled |
| follow / stay | counterfactual and mid-episode swap interventions |

### 1.3 Replay operations (what a rule can do to a sample)
| Operation | Changes | Example rules |
|---|---|---|
| relabel goal | `K := Z`, recompute reward | standard HER |
| keep message | `M` stays as sent for `G` | standard HER |
| refresh message for `G` | `M := π_s(·∣G)` (current speaker) | A&D correction |
| redraw message for `K` (sampled) | `M := m ~ π_s(·∣K)` | TCHR |
| borrow message for `K` | `M :=` message of a fresh episode with goal `K` | TCHR-log |
| canonicalise message for `K` | `M := mode / noiseless π_s(·∣K)` | canon, canon_rel |
| reweight | weight `π_s(M∣K)/π_s(M∣G)` | importance weighting |
| drop / mask message | `M := ∅` | masking variants |
| route goal | listener input `:= K` (goal label); decode `M` at test | belief listener (reference only) |
| gate ratio | `ρ_eff = ρ(1 − Î(Z;M)/Î(G;M))` | gated, borrow_gate |

---

## 2. Phenomena (what we observed)

| ID | Phenomenon | Evidence | Status |
|---|---|---|---|
| P1 | **Communication trap**: standard relabeling keeps the listener message-blind; success settles at ≈1/K | S–L K=3: message use 0.001; I(K;M) peaks 1.20 → drains to 0.17 bits while I(G;M)=1.34 | R |
| P2 | **Silent**: return/success still rise (0.24 → 0.33 at K=3), tiny seed variance | `K3_sparse_mech.json` | R |
| P3 | Graded in ρ, no sharp threshold; message use ≈ halves per +0.1 ρ, ~0 from ρ=0.5 | ratio sweep, 16 seeds | 1 |
| P4 | **Prevents more than destroys**: switching a communicating listener to standard relabeling only erodes use (0.148→0.097); TCHR rescues a trapped one (0→0.127) | `app:switch` | 1 |
| P5 | Trap at every K (3–12) with the attention listener; MLP listener's K≥8 collapse is a binding limit, not communication | scaling + perfect-speaker MLP control | R (K=3,8,12) |
| P6 | Protocols are referential (counterfactual follow ≈ success; swap mid-episode changes course) but partly pair-specific (cross-play drop) | interventions, cross-play | 1 |
| P7 | **Channel-noise inheritance**: message-trained listeners do worse than goal-trained ones as the channel gets noisier | perfect K=8 gap 0.07; q=0.75 gap 0.23 | 1–R |
| P8 | **Co-adaptation**: a crisper listener yields a better learned speaker (I(G;M) 2.62 vs 2.43 bits at K=8) | `why/attn_K8_dec.json` | 1 |
| P9 | Heavy relabeling hurts final success with an unreliable speaker even when consistent (q=0.75: TCHR 0.54 < none 0.65) | `lead/summary.json` | R |
| P10 | Masking fails below 1/K; zeroing messages *without* relabeling also collapses → empty-message input is the problem | dropmsg 0.15 (MLP) | 1 |
| P11 | Transfers to LM hint training when hint meaning must be learned (hint use 0.20 vs 0.73 TCHR); natural-language hints: slowdown only | `llm_pilot/` | 3 seeds |
| P12 | Dialogue: regenerating only the speaker's turns fails with a responsive listener (0.19 < standard 0.33); full/lazy regeneration works | `app:dialogue` | 1 |

---

## 3. Mechanisms (why)

| ID | Mechanism | Formal / empirical support | Explains |
|---|---|---|---|
| M1 | **Dilution**: `I_train(K;M) ≤ (1−ρ)I(G;M) + ρI(Z;M)`; `I(Z;M)=0` while the listener ignores messages | Lemma 1 (assumes B ⊥ (G,Z,M); on-target relabeling violates this) | P1, P3 |
| M2 | **Self-confirming lock-in**: ignoring word `m_j` is self-confirming iff `d_j − d_n ≥ s* = log(w_j/w_n)/log(1/γ)` | Prop 1 (fixed-point, commitment level); parameter-free test: 29 locked cells ≤0.016 use, 9 free ≥0.023; ranks no better than Lemma bound (0.87/0.92 vs 0.79/0.94) | P1, P3, TCHR failure at q=0.75, ρ=0.8 (MLP) |
| M3 | **Consistency principle**: a relabeled sample's goal-dependent inputs must agree with its relabeled goal | TCHR, TCHR-log, dialogue (Prop 3), LLM hints | P1 fix, P12 |
| M4 | **Relabeling's value = rewarded on-target samples** (speed) | reweighting escapes but adds nothing (0.213 vs 0.239); any-goal relabel keeps comm but loses speed (AUC 0.05 vs 0.22) | why redraw > drop |
| M5 | **Training-input noise**: TD on noisy/ambiguous messages learns blurred values per word; training on a clean input learns crisp per-goal values | goal-trained vs decoded-message (`tchr_dec`) listener; canon results | P7 |
| M6 | **Speaker–listener feedback**: listener quality → speaker's learning signal → channel quality | I(G;M) differences across rules | P8, large gaps with learned speaker |
| M7 | **Concentration**: heavy relabeling concentrates replay on landmarks already reached (cf. coverage collapse, Bonin 2026) | gate helps where channel noisy (+0.08 K=8 learned, +0.05 q=0.75) | P9 |
| M8 | Empty-message input never seen at test breaks learning | dropmsg collapse | P10 |

---

## 4. Moderators (conditions that change outcomes)

| Moderator | Effect |
|---|---|
| ρ | larger → more dilution, lower s* (M1, M2) |
| speaker reliability q | q ≤ 0.5 (≤0.33 bits): nothing communicates without help; lower q → larger channel-noise penalty (M5) |
| γ | predicted to shift s*; sweep inconclusive (confounded with learnability) — dropped from paper |
| K | trap at all K; reliable-speaker benefit of fixes grows with K |
| listener architecture | MLP cannot bind words to landmarks at K≥8 (P5) |
| learned vs fixed speaker | learned adds co-adaptation (M6) |
| message type | discrete vs continuous: count-based rules excluded for continuous |
| dialogue responsiveness | decides which turns must be redrawn (Prop 3) |
| hint prior meaning (LLM) | grounded hints → slowdown only |

---

## 5. Interventions (methods) and their properties

| Rule | Op (§1.3) | Needs | Arch-blind | Continuous | Trap | Final vs none | Speed | Status | Prior work |
|---|---|---|---|---|---|---|---|---|---|
| standard HER | relabel + keep | goal labels | ✓ | ✓ | **falls in** | − | − | R | Andrychowicz 2017 |
| A&D refresh + HER | refresh for G | speaker policy | ✓ | ✓ | falls in | − | − | 1 | Ahilan & Dayan 2021 |
| reweighting | reweight | speaker likelihoods (discrete) | ✓ | ✗ | escapes | ≈ none | ≈ none | R | Rauber 2019 (HPG), Foerster 2017 |
| masking variants | drop | — | ✓ | ✓ | n/a (collapses) | ≪ none | — | 1 | — |
| **TCHR** | redraw (sampled) for K | speaker policy | ✓ | ✓ | escapes | + reliable/MLP; ≈ learned+attn; − noisy | ++ | R | variant of A&D (goal z instead of g) |
| **TCHR-log** (borrow) | borrow for K | recent episodes + goals | ✓ | ✓ | escapes | ≈ TCHR | ≈ TCHR | R | new (small) |
| borrow + gate | borrow + gate | + I estimates (counts) | ✓ | ✗ (counts) | escapes | ≥ TCHR on noisy | ≈ TCHR | R | new (small); gate ~ Bonin 2026 motivation |
| **canonical (canon / canon_rel)** | canonicalise for K | speaker policy (mode / noiseless) | ✓ | ✓ | escapes | **> TCHR everywhere screened so far** | **> TCHR** | **8s** | variant of A&D + TCHR (deliberately off-policy, noiseless) |
| belief / goal-trained | route goal | **privileged** goal input + decoder | ✗ | ✗ (counts) | avoids by construction | n/a | n/a | R | QMDP, SOM, HRL workers (HAC/HIRO), MCIL/GRIF |

Out of scope as a competitor: the goal-trained (belief) listener uses privileged goal inputs and a separate decoder, so it is
neither architecture-blind nor a realistic replay method; it is kept only as a diagnostic of mechanism M5. Realistic
candidates: TCHR, TCHR-log, canonical replay.

Exploratory, discarded: count-only TCHR (drifts with learned speaker), any-goal TCHR (no speed), dropmsg (collapse), fixed-schedule decay (erratic), embedding listener v1 (fails), count-based canonical (not continuous-ready).

### 5.1 Canonical-message screen so far (8 seeds, same seeds per row)
| Setting | none | TCHR | canon | canon_rel |
|---|---|---|---|---|
| MLP, K=3 | 0.199 | 0.391 | 0.556 | 0.547 |
| Attn, learned, K=3 | 0.808 | 0.803 | **0.946** | 0.826 |
| Attn, learned, K=8 | 0.523 | 0.423 | 0.594 | 0.572 |
| Attn, q=0.5, K=3 | 0.495 | 0.345 | 0.580 | **0.616** |

AUC moves the same way (e.g. attn K=3: canon 0.707 vs TCHR 0.552). Pending: q=0.75, 0.9, perfect K=8/12, continuous messages.

---

## 6. Relations (how the pieces connect)

```
standard HER ──keeps M, relabels K──▶ inconsistent samples ──M1──▶ I(K;M) drains
        │                                                      │
        └── listener ignores M ──▶ I(Z;M)=0 ──M2──▶ self-confirming (P1, silent P2)

M3 (consistency) ─▶ redraw / borrow / canonicalise / route  ─▶ escape P1
M4 (on-target samples = speed) ─▶ redraw ≻ drop (reweight, mask)
M5 (channel noise) + M6 (co-adaptation) ─▶ sampled redraws (TCHR) inherit noise
                                        ─▶ canonical redraw / goal routing do not
M7 (concentration) ─▶ gate helps with noisy channels
```

---

## 7. Prior-work map (what is not ours)

| Idea | Closest prior work |
|---|---|
| regenerate replayed messages from current speaker | Ahilan & Dayan, ICLR 2021 (original goal; staleness) |
| HER validity when communication = goals | HRL relabeling: HAC (Levy 2019), HIRO (Nachum 2018); noted by A&D |
| act on a belief over goals | QMDP (Littman 1995), SOM (Raileanu 2018), BAD (Foerster 2019) |
| shared instruction/goal representation + hindsight | MCIL (Lynch & Sermanet 2021), GRIF (Myers 2023) |
| emergent language as HER relabeler | ETHER (Denamganaï 2023): goal-conditioned agent, no goal-blind follower |
| importance weighting across goals | Hindsight Policy Gradients (Rauber 2019) |
| relabeling collapse onto visited region | Bonin et al. 2026 (coverage collapse) |
| privileged-information teachers biasing students | Harne et al. 2026 |

Not found anywhere: the communication trap itself, its lock-in condition, the channel-noise/co-adaptation account, deliberately noiseless (canonical) message relabeling.

---

## 8. Open questions

1. Does canonical replay hold up in the remaining settings and with continuous messages? (screen running)
2. Replicate canonical replay (3 × 32 seeds) if the screen holds, against none, standard, TCHR and TCHR-log.
3. Why does canonicalising **all** samples help much more than relabeled-only at attn K=3 (0.946 vs 0.826) but not elsewhere?
4. Does canonical replay remove the q=0.75 heavy-relabeling penalty (P9)?
5. Formalise M5: a bound on the value error from training on noisy messages vs their mode.
6. Dialogue and LLM-hint versions of canonical replay (noiseless turns / greedy hints).
