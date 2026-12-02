# Multi-turn dialogue: which turns must hindsight replay regenerate? (Dec 2026)

Runner `her_dialogue.py`; scripts `run_dialogue.sh` (main grid and controls), `run_dialogue2.sh` (own-view
listener) and `run_dialogue3.sh` (second seed set for the close calls; the third `list` set, `--seed 2`, was run by
hand with the same arguments). Results `results/dialogue/*.json`, logs `run*.log`, table `results/dialogue/summary.md`
(`python summarize_dialogue.py --tex ../paper/figures` also writes the paper's tables and macros); figure
`python make_dialogue_figures.py` (writes `../paper/figures/dialogue.pdf` and `results/dialogue/dialogue.png`).
All runs: 32 seeds, sparse reward, rho = 0.8, on-target relabeling, 1e7 steps, attention listener, JaxMARL physics.

## Finding (short)

Consistent replay must regenerate **every turn that depends on the goal**: the speaker's turns and every listener
turn that comes after a speaker turn and responds to it. Regenerating only the speaker's turns (TCHR-speaker) is exact
when the listener's words ignore the speaker. That includes every one-round dialogue, where the listener speaks first.
With a responsive listener, TCHR-speaker keeps the listener's later words as stale messages about the original goal,
and pairs truthful answers about z with questions asked about g. Whether that costs anything depends on where the goal
information lives in the dialogue:

| where the goal lives | TCHR-speaker | full regeneration | evidence (K=3 / K=8, R=3, 32 seeds) |
|---|---|---|---|
| speaker's answers (learned speaker learns a bit code, I(G;S) ~ 1.2 bits) | ok, within noise of full | ok | 0.456 vs 0.491 (64 seeds) |
| question-answer pairs + listener's repeated word (perfect yes/no speaker) | **below standard HER** | needed; = no relabeling (K=3), best (K=8) | 0.19 / 0.33 / 0.64 ; 0.085 / 0.13 / 0.21 (spk / std / full) |
| only the listener's own words (listener's moves read only its words) | **identical to standard HER** | needed; best of all rules | 0.344 = 0.344 vs 0.762 ; 0.134 = 0.134 vs 0.307 |

So: regenerate the whole dialogue (alternate the current listener and the current speaker under z) unless the listener's
words provably ignore the speaker. It costs R listener-word evaluations per relabeled sample on top of TCHR-speaker's.

Caveats. (1) Run-to-run noise is large: TCHR-speaker and full are the *same algorithm* for the non-responsive `list`
listener (bitwise-identical runs with `--shared_key`), yet three independent 32-seed sets gave 0.458/0.418/0.462 vs
0.537/0.502/0.455. Gaps below ~0.08 between single runs are not resolved; all conclusions above rest on larger gaps
or on exact identities. (2) K=8 with a learned speaker learns little within 1e7 steps under any rule (the speaker
reaches about 1 of 3 bits), as in the one-message task; TCHR rules learn faster (AUC 0.12 vs 0.06) but end near 1/K.
(3) Mask fails in every setting (0.01-0.04, below 1/K). The main session's one-message runs show the same
(`results/base/*mask*`): an empty dialogue never occurs at test time, and masking moves most rewarded samples out of
the context the listener acts in.

## Task

JaxMARL speaker-listener with K landmarks (her_slk.py's environment). Before the listener moves, R rounds of
dialogue: in round r the goal-blind listener says a word l_r in {0..K-1} ("is it landmark l_r?"), then the speaker
(sees the goal and the dialogue so far) replies s_r in {0, 1}. The speaker's vocabulary (2) is smaller than K, so the
goal cannot be named in one word; with R = 1 the team can at best halve the uncertainty (K = 3) and with R = 3 it can
identify the goal at K = 3 and narrow it to 1 of 3 asked landmarks or 5 others at K = 8 (ask-protocol optimum 0.5).
The listener sees the dialogue for the whole episode.

Listener words (`--lwords`):
* `ask` (responsive, main): ask the nearest landmark; until the speaker replies 1, ask the next nearest; after a 1,
  repeat the landmark that got it. l_r depends on s_<r.
* `list` (non-responsive control): ask the (r+1)-th nearest landmark. Same information as `ask` for a truthful
  speaker, but l_r depends only on the listener's observation.
* `learned`: a learned word Q-head over (observation, dialogue so far), bootstrapping into the movement Q.

Listener view (`--lview`): `all` (the movement network's query is computed from the whole dialogue) or `own` (only
from its own words: a listener that "commits out loud", whose state after the dialogue is its own last words).

Speaker: per-turn Q-learning over the stored dialogue with hindsight over all K goals plus positive signalling.
Hindsight is valid for the speaker for the same reason as in the one-message case (Prop. speaker hindsight): given
the dialogue so far, the listener's next word and its moves do not depend on the goal, so (h_r, s_r) -> l_{r+1} and
(dialogue) -> reached landmark are goal-free transitions. `--oracle 1` replaces it by a truthful answerer.

Rules for the listener's movement samples (`--methods`): `none`; `naive` (standard HER: keep every stored turn);
`tchr_s` (regenerate the speaker's turns under z with the current speaker, keep the stored listener turns);
`tchr_full` (regenerate the dialogue by alternating the current listener and the current speaker under z, from the
listener's stored observation at t = 0); `mask` (relabeled samples carry an empty dialogue).

Metrics as in her_slk.py plus: I(G;S)/I(K;S) on the tuple of speaker turns (stored / trained-on), I(G;L_R)/I(K;L_R)
on the listener's last word, "incoherent": fraction of relabeled samples whose listener turns are not what the
greedy listener would say after the speaker turns in the sample; interventions: cf (speaker answers for j != g in
every round, listener responds), mid (answers for g in round 1, for j afterwards; meaningful for R >= 2; for R = 1
it equals the true dialogue), swap (true dialogue, replaced by the cf dialogue at t = T/2); responsiveness: fraction
of greedy dialogues whose 2nd listener word changes when the 1st speaker turn is flipped.

## Theory

Write the dialogue d = (l_1, s_1, ..., l_R, s_R), h_r = (l_<r, s_<r), listener words l_r ~ pi_l(. | o, h_r),
speaker turns s_r ~ pi_s(. | g, h_r, l_r), and let the listener's moves read phi(d) (all: phi(d) = d; own:
phi(d) = l). Since the listener is goal-blind, at deployment

    p(k | o, d) ∝ p(k) prod_r pi_s(s_r | k, h_r, l_r)          (the listener's own factors do not depend on k).

The lemma of the paper applies to whatever part of phi(d) depends on the goal: those are the "messages". In the
causal graph g -> s_1 -> l_2 -> s_2 -> ..., they are the speaker's turns and the listener turns downstream of a
speaker turn.

1. Non-responsive listener (pi_l depends on (o, l_<r) only; includes every first listener turn and so all R = 1
   dialogues). Stored listener turns have the same law under every goal, so (stored l, s'_r ~ pi_s(. | z, h'_r, l_r))
   has exactly the deployment law of a dialogue under z. TCHR-speaker = full regeneration (identical samples when
   pi_l is deterministic, as for `list`/`ask` at R = 1).
2. Responsive listener. Under TCHR-speaker the stored l_r (r >= 2) answered speaker turns produced for g, not the
   regenerated ones: the sample is a dialogue the listener would not produce (incoherent). Two consequences:
   (a) the listener's later words are stale messages: they carry information about g, which under relabeling is
   paired with the reward goal z, so the dilution lemma applies to them with M := L; (b) the regenerated speaker
   turns are still drawn from pi_s(. | z, ...), so the speaker-likelihood factor in p(k | o, d) keeps its deployment
   form and the replay still links speaker turns to goals, but at histories the speaker and listener never visit.
   * phi(d) = l (own view): the listener reads nothing TCHR-speaker regenerates, so TCHR-speaker is exactly
     standard HER for the listener; only full regeneration is consistent.
   * phi(d) = d (all view): the speaker channel survives (b) but the listener's own words, which on-policy are its
     most direct summary of the dialogue (after a 1 the last word *is* the goal), are drained by (a).
3. Full regeneration (alternate current pi_l and current pi_s(. | z)) gives a dialogue with the deployment law under z
   and is consistent in both cases. It needs the listener's observation at dialogue time (stored) and that the
   dialogue does not change the physical state (cheap talk); if words were interleaved with moves, regenerated
   listener words could imply different moves, and the trajectory would also be counterfactual.

Rule of thumb: regenerate the descendants of the goal in the dialogue's causal graph, i.e. every turn from the first
speaker turn on, unless the listener's later words provably ignore the speaker.

## Results
(generated by `python summarize_dialogue.py`; success ± s.e., message use, AUC = mean success over training)

| config | rule | success | msg use | AUC | I(G;S) | I(K;S) | I(K;L_R) | incoh. | cf f/s | mid f/s | swap f/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ask_K3_R1 | None | 0.577 ± 0.023 | 0.272 | 0.282 | 0.61 | 0.61 | 0.00 | 0.00 | 0.58/0.18 | 0.18/0.57 | 0.47/0.18 |
| ask_K3_R1 | Standard | 0.338 ± 0.004 | 0.008 | 0.235 | 0.59 | 0.05 | 0.42 | 0.00 | 0.35/0.33 | 0.33/0.34 | 0.34/0.33 |
| ask_K3_R1 | TCHR-speaker | 0.541 ± 0.024 | 0.203 | 0.374 | 0.60 | 0.64 | 0.21 | 0.00 | 0.54/0.22 | 0.22/0.54 | 0.46/0.24 |
| ask_K3_R1 | Full | 0.519 ± 0.021 | 0.196 | 0.353 | 0.58 | 0.61 | 0.19 | 0.00 | 0.53/0.23 | 0.23/0.52 | 0.43/0.26 |
| ask_K3_R1 | Mask | 0.035 ± 0.015 | 0.005 | 0.019 | 0.59 | 0.44 | 0.01 | 0.00 | 0.03/0.03 | 0.03/0.04 | 0.03/0.03 |
| ask_K3_R3 | None | 0.503 ± 0.037 | 0.192 | 0.199 | 1.20 | 1.20 | 0.07 | 0.00 | 0.50/0.21 | 0.46/0.24 | 0.43/0.22 |
| ask_K3_R3 | Standard | 0.340 ± 0.007 | 0.010 | 0.222 | 1.17 | 0.18 | 0.05 | 0.00 | 0.34/0.33 | 0.33/0.34 | 0.34/0.33 |
| ask_K3_R3 | TCHR-speaker | 0.440 ± 0.027 | 0.108 | 0.265 | 1.15 | 0.97 | 0.04 | 0.49 | 0.45/0.27 | 0.42/0.30 | 0.39/0.30 |
| ask_K3_R3 | Full | 0.518 ± 0.026 | 0.193 | 0.326 | 1.15 | 1.01 | 0.27 | 0.00 | 0.52/0.23 | 0.48/0.28 | 0.45/0.26 |
| ask_K3_R3 | Mask | 0.018 ± 0.010 | 0.001 | 0.007 | 0.96 | 0.73 | 0.03 | 0.00 | 0.02/0.02 | 0.02/0.02 | 0.02/0.02 |
| ask_K8_R1 | None | 0.173 ± 0.015 | 0.078 | 0.064 | 0.75 | 0.75 | 0.00 | 0.00 | 0.18/0.08 | 0.09/0.18 | 0.16/0.09 |
| ask_K8_R1 | Standard | 0.130 ± 0.003 | -0.000 | 0.111 | 0.74 | 0.03 | 1.38 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| ask_K8_R1 | TCHR-speaker | 0.152 ± 0.005 | 0.020 | 0.129 | 0.74 | 0.74 | 1.15 | 0.00 | 0.15/0.13 | 0.13/0.15 | 0.14/0.14 |
| ask_K8_R1 | Full | 0.147 ± 0.003 | 0.016 | 0.123 | 0.75 | 0.75 | 1.20 | 0.00 | 0.14/0.13 | 0.13/0.15 | 0.14/0.14 |
| ask_K8_R1 | Mask | 0.017 ± 0.006 | -0.000 | 0.014 | 0.76 | 0.50 | 0.01 | 0.00 | 0.02/0.02 | 0.02/0.02 | 0.02/0.02 |
| ask_K8_R3 | None | 0.179 ± 0.011 | 0.072 | 0.060 | 1.00 | 1.00 | 0.00 | 0.00 | 0.18/0.10 | 0.18/0.10 | 0.16/0.10 |
| ask_K8_R3 | Standard | 0.132 ± 0.003 | 0.001 | 0.110 | 0.97 | 0.04 | 0.32 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| ask_K8_R3 | TCHR-speaker | 0.146 ± 0.003 | 0.015 | 0.119 | 0.96 | 0.96 | 0.31 | 0.50 | 0.14/0.13 | 0.15/0.13 | 0.13/0.14 |
| ask_K8_R3 | Full | 0.152 ± 0.004 | 0.020 | 0.123 | 0.95 | 0.94 | 0.45 | 0.00 | 0.15/0.13 | 0.16/0.13 | 0.14/0.14 |
| ask_K8_R3 | Mask | 0.024 ± 0.007 | -0.001 | 0.014 | 1.00 | 0.57 | 0.01 | 0.00 | 0.02/0.02 | 0.02/0.02 | 0.02/0.02 |
| list_K3_R3 | None | 0.484 ± 0.031 | 0.172 | 0.207 | 1.19 | 1.19 | 0.00 | 0.00 | 0.49/0.24 | 0.48/0.24 | 0.42/0.25 |
| list_K3_R3 | Standard | 0.333 ± 0.004 | 0.000 | 0.229 | 1.12 | 0.16 | 0.23 | 0.00 | 0.33/0.34 | 0.34/0.34 | 0.33/0.34 |
| list_K3_R3 | TCHR-speaker | 0.458 ± 0.024 | 0.124 | 0.284 | 1.26 | 1.06 | 0.11 | 0.00 | 0.45/0.27 | 0.45/0.29 | 0.41/0.29 |
| list_K3_R3 | Full | 0.537 ± 0.028 | 0.206 | 0.325 | 1.27 | 1.17 | 0.09 | 0.00 | 0.53/0.23 | 0.52/0.26 | 0.46/0.25 |
| list_K3_R3 | Mask | 0.009 ± 0.003 | 0.000 | 0.006 | 0.90 | 0.71 | 0.00 | 0.00 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| list_K8_R3 | None | 0.165 ± 0.016 | 0.064 | 0.058 | 0.99 | 0.99 | 0.00 | 0.00 | 0.16/0.09 | 0.17/0.09 | 0.15/0.09 |
| list_K8_R3 | Standard | 0.132 ± 0.003 | 0.000 | 0.110 | 0.95 | 0.04 | 0.06 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| list_K8_R3 | TCHR-speaker | 0.155 ± 0.005 | 0.022 | 0.122 | 0.95 | 0.94 | 0.05 | 0.00 | 0.15/0.13 | 0.16/0.13 | 0.14/0.14 |
| list_K8_R3 | Full | 0.148 ± 0.004 | 0.018 | 0.122 | 0.95 | 0.96 | 0.05 | 0.00 | 0.15/0.13 | 0.15/0.12 | 0.13/0.14 |
| list_K8_R3 | Mask | 0.012 ± 0.004 | 0.000 | 0.010 | 0.95 | 0.63 | 0.00 | 0.00 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| oracle_ask_K3_R3 | None | 0.642 ± 0.033 | 0.348 | 0.283 | 0.00 | 0.00 | 1.58 | 0.00 | 0.64/0.12 | 0.26/0.42 | 0.50/0.13 |
| oracle_ask_K3_R3 | Standard | 0.334 ± 0.005 | -0.001 | 0.221 | 0.00 | 0.00 | 0.08 | 0.00 | 0.33/0.34 | 0.33/0.34 | 0.33/0.33 |
| oracle_ask_K3_R3 | TCHR-speaker | 0.192 ± 0.035 | 0.070 | 0.107 | 0.00 | 0.03 | 0.95 | 0.53 | 0.19/0.09 | 0.24/0.22 | 0.15/0.10 |
| oracle_ask_K3_R3 | Full | 0.640 ± 0.029 | 0.316 | 0.423 | 0.00 | 0.02 | 1.40 | 0.00 | 0.64/0.17 | 0.27/0.47 | 0.53/0.18 |
| oracle_ask_K3_R3 | Mask | 0.016 ± 0.006 | 0.000 | 0.008 | 0.00 | 0.00 | 1.25 | 0.00 | 0.01/0.02 | 0.11/0.12 | 0.01/0.01 |
| oracle_ask_K8_R3 | None | 0.034 ± 0.007 | 0.027 | 0.011 | 0.00 | 0.00 | 0.30 | 0.00 | 0.03/0.01 | 0.01/0.02 | 0.01/0.01 |
| oracle_ask_K8_R3 | Standard | 0.131 ± 0.003 | -0.002 | 0.110 | 0.00 | 0.00 | 0.02 | 0.00 | 0.13/0.13 | 0.14/0.13 | 0.13/0.13 |
| oracle_ask_K8_R3 | TCHR-speaker | 0.085 ± 0.013 | 0.020 | 0.049 | 0.00 | 0.01 | 0.17 | 0.59 | 0.08/0.06 | 0.06/0.09 | 0.06/0.06 |
| oracle_ask_K8_R3 | Full | 0.214 ± 0.018 | 0.149 | 0.127 | 0.00 | 0.01 | 0.62 | 0.00 | 0.21/0.04 | 0.11/0.09 | 0.12/0.06 |
| oracle_ask_K8_R3 | Mask | 0.016 ± 0.006 | 0.003 | 0.011 | 0.00 | 0.00 | 0.23 | 0.00 | 0.02/0.01 | 0.01/0.01 | 0.01/0.01 |
| learned_K3_R3 | None | 0.519 ± 0.032 | 0.207 | 0.207 | 1.15 | 1.15 | 0.08 | 0.00 | 0.52/0.21 | 0.49/0.21 | 0.43/0.22 |
| learned_K3_R3 | Standard | 0.334 ± 0.004 | 0.002 | 0.230 | 1.20 | 0.08 | 0.15 | 0.18 | 0.34/0.34 | 0.34/0.33 | 0.33/0.34 |
| learned_K3_R3 | TCHR-speaker | 0.476 ± 0.023 | 0.144 | 0.309 | 1.24 | 1.14 | 0.13 | 0.26 | 0.48/0.26 | 0.47/0.27 | 0.42/0.28 |
| learned_K3_R3 | Full | 0.439 ± 0.025 | 0.108 | 0.285 | 1.26 | 1.07 | 0.16 | 0.10 | 0.44/0.28 | 0.44/0.28 | 0.39/0.29 |
| learned_K3_R3 | Mask | 0.007 ± 0.001 | 0.000 | 0.004 | 0.89 | 0.72 | 0.00 | 0.24 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| learned_K8_R3 | None | 0.168 ± 0.013 | 0.055 | 0.059 | 0.94 | 0.94 | 0.01 | 0.00 | 0.17/0.11 | 0.17/0.10 | 0.16/0.11 |
| learned_K8_R3 | Standard | 0.132 ± 0.003 | 0.000 | 0.109 | 0.98 | 0.03 | 0.00 | 0.60 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| learned_K8_R3 | TCHR-speaker | 0.148 ± 0.003 | 0.016 | 0.121 | 0.95 | 0.93 | 0.00 | 0.57 | 0.15/0.13 | 0.15/0.13 | 0.13/0.14 |
| learned_K8_R3 | Full | 0.149 ± 0.004 | 0.019 | 0.120 | 0.95 | 0.94 | 0.01 | 0.15 | 0.15/0.13 | 0.15/0.13 | 0.13/0.14 |
| learned_K8_R3 | Mask | 0.009 ± 0.004 | 0.000 | 0.006 | 0.95 | 0.67 | 0.00 | 0.51 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| own_ask_K3_R3 | None | 0.377 ± 0.016 | 0.055 | 0.173 | 1.16 | 1.16 | 0.15 | 0.00 | 0.38/0.30 | 0.32/0.36 | 0.35/0.31 |
| own_ask_K3_R3 | Standard | 0.355 ± 0.011 | 0.021 | 0.236 | 1.15 | 0.25 | 0.08 | 0.00 | 0.36/0.32 | 0.34/0.35 | 0.34/0.33 |
| own_ask_K3_R3 | TCHR-speaker | 0.355 ± 0.011 | 0.021 | 0.236 | 1.15 | 1.08 | 0.08 | 0.56 | 0.36/0.32 | 0.34/0.35 | 0.34/0.33 |
| own_ask_K3_R3 | Full | 0.351 ± 0.012 | 0.025 | 0.237 | 1.12 | 1.05 | 0.33 | 0.00 | 0.36/0.33 | 0.33/0.35 | 0.35/0.32 |
| own_ask_K3_R3 | Mask | 0.030 ± 0.015 | -0.000 | 0.021 | 0.99 | 0.73 | 0.01 | 0.00 | 0.03/0.03 | 0.03/0.03 | 0.03/0.03 |
| own_ask_K8_R3 | None | 0.117 ± 0.007 | 0.001 | 0.044 | 0.98 | 0.98 | 0.01 | 0.00 | 0.12/0.11 | 0.12/0.12 | 0.11/0.11 |
| own_ask_K8_R3 | Standard | 0.132 ± 0.003 | 0.001 | 0.109 | 0.97 | 0.05 | 0.34 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| own_ask_K8_R3 | TCHR-speaker | 0.132 ± 0.003 | 0.001 | 0.109 | 0.97 | 1.00 | 0.34 | 0.54 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| own_ask_K8_R3 | Full | 0.131 ± 0.003 | 0.000 | 0.111 | 0.97 | 0.98 | 0.50 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| own_ask_K8_R3 | Mask | 0.012 ± 0.004 | -0.000 | 0.012 | 0.99 | 0.62 | 0.01 | 0.00 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| own_oracle_ask_K3_R3 | None | 0.695 ± 0.046 | 0.389 | 0.326 | 0.00 | 0.00 | 1.58 | 0.00 | 0.70/0.12 | 0.28/0.44 | 0.55/0.11 |
| own_oracle_ask_K3_R3 | Standard | 0.344 ± 0.011 | 0.010 | 0.248 | 0.00 | 0.00 | 0.10 | 0.00 | 0.35/0.33 | 0.33/0.34 | 0.34/0.33 |
| own_oracle_ask_K3_R3 | TCHR-speaker | 0.344 ± 0.011 | 0.010 | 0.248 | 0.00 | 0.02 | 0.10 | 0.65 | 0.35/0.33 | 0.33/0.34 | 0.34/0.33 |
| own_oracle_ask_K3_R3 | Full | 0.762 ± 0.034 | 0.430 | 0.541 | 0.00 | 0.01 | 1.41 | 0.00 | 0.77/0.12 | 0.30/0.49 | 0.63/0.12 |
| own_oracle_ask_K3_R3 | Mask | 0.009 ± 0.003 | 0.003 | 0.005 | 0.00 | 0.00 | 1.31 | 0.00 | 0.01/0.01 | 0.01/0.01 | 0.01/0.01 |
| own_oracle_ask_K8_R3 | None | 0.070 ± 0.014 | 0.060 | 0.018 | 0.00 | 0.00 | 0.30 | 0.00 | 0.07/0.01 | 0.03/0.04 | 0.03/0.01 |
| own_oracle_ask_K8_R3 | Standard | 0.134 ± 0.003 | 0.001 | 0.110 | 0.00 | 0.00 | 0.02 | 0.00 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| own_oracle_ask_K8_R3 | TCHR-speaker | 0.134 ± 0.003 | 0.001 | 0.110 | 0.00 | 0.01 | 0.02 | 0.86 | 0.13/0.13 | 0.13/0.13 | 0.13/0.13 |
| own_oracle_ask_K8_R3 | Full | 0.307 ± 0.011 | 0.192 | 0.206 | 0.00 | 0.03 | 1.47 | 0.00 | 0.30/0.09 | 0.18/0.20 | 0.26/0.10 |
| own_oracle_ask_K8_R3 | Mask | 0.018 ± 0.007 | -0.000 | 0.012 | 0.00 | 0.00 | 0.23 | 0.00 | 0.02/0.02 | 0.02/0.02 | 0.01/0.02 |

| config (all seed sets) | rule | seeds | success | msg use | AUC | per-set success |
|---|---|---|---|---|---|---|
| ask_K3_R3 | TCHR-speaker | 64 | 0.456 ± 0.018 | 0.122 ± 0.017 | 0.273 | 0.440 / 0.471 |
| ask_K3_R3 | Full | 64 | 0.491 ± 0.018 | 0.161 ± 0.017 | 0.302 | 0.518 / 0.464 |
| list_K3_R3 | TCHR-speaker | 96 | 0.446 ± 0.013 | 0.114 ± 0.013 | 0.279 | 0.458 / 0.418 / 0.462 |
| list_K3_R3 | Full | 96 | 0.498 ± 0.015 | 0.166 ± 0.015 | 0.306 | 0.537 / 0.502 / 0.455 |

## Reading the results

* **R = 1 (Prop. (i)).** TCHR-speaker 0.541 vs full 0.519 (K=3), 0.152 vs 0.147 (K=8): equivalent. With
  `--shared_key` the two give bitwise-identical runs (checked on CPU, 5e5 steps), as they must, because the first
  listener word depends only on the observation.
* **Non-responsive listener (`list`), R = 3.** Same algorithm, so the gaps are noise (see caveat). Incoherence is 0.
* **Responsive listener, learned speaker, whole dialogue.** The speaker learns to encode the goal in the tuple of its
  answers (I(G;S) 1.15-1.20 bits of log2 3), so regenerated answers alone carry the goal. TCHR-speaker escapes the trap
  (standard 0.340, I(K;S) drains to 0.18 bits; TCHR-speaker keeps I(K;S) 0.97) even though 49% of its relabeled
  dialogues are incoherent. Its replay drains the listener's own last word (I(K;L_R) 0.04 vs 0.27 under full), but the
  listener reads the answers instead.
* **Responsive listener, perfect speaker, whole dialogue.** The answers alone carry nothing about the goal (I(G;S) = 0: they
  say which of the listener's nearest landmarks it is, which is independent of the landmark's identity). The goal is in which question got the yes, and the listener's last word repeats it (I(G;L_R) = log2 3
  at K=3). TCHR-speaker samples say "no" to the repeated question and "yes" to a question that was then abandoned, a
  combination never seen on policy. The listener learns contradictory word meanings and ends below the message-blind
  level (0.192 at K=3; 0.085 at K=8). Its interventions show it still reacts to the dialogue (cf follow 0.19 vs stay
  0.09), just wrongly. Full regeneration: 0.640 (= none 0.642) at K=3, 0.214 at K=8 (none 0.034, standard 0.131; the
  ask-protocol optimum is 0.5).
* **Listener reads only its own words.** TCHR-speaker produces exactly standard HER's numbers (the listener's inputs are
  unchanged; I(K;L_R) drains to 0.10 / 0.02). Full regeneration keeps I(K;L_R) at 1.41 / 1.47 bits. With the perfect
  speaker it beats every rule, including no relabeling: 0.762 vs 0.695 (K=3), 0.307 vs 0.070 (K=8). Message use is
  0.430 / 0.192, counterfactual follow 0.77 / 0.30 and swap follow 0.63 / 0.26. With a learned speaker no rule
  communicates, because the speaker encodes the goal in answers this listener cannot see.
* **Learned listener words.** Words become only weakly responsive (a flipped first answer changes the second word in
  ~23% of dialogues at K=3) and carry little goal information (I(G;L) 0.08). TCHR-speaker and full are within noise
  (0.476 vs 0.439).
* **Interventions.** Wherever a rule communicates, the listener follows a counterfactual dialogue (cf follow about equal
  to success, stay well below) and changes course when the cf dialogue is swapped in at T/2. Under standard HER, follow
  = stay = 1/K. In the mid-dialogue swap (answers for g in round 1, then for j), listeners end at j and g in proportion to
  how much of the protocol the swapped rounds carry. With the perfect speaker at K=3 the first answer mostly decides
  (mid follow 0.27, stay 0.47 under full).

