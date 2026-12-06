# Three-goal canonical replay control

This independent experiment extends the [public speaker–listener trainer at commit 2469a964](https://github.com/myan266/Looking-Back-Tuning-Out/blob/2469a964b16755e22bbcd5ab6d6f1501a6b45b5a/rewrite/jaxmarl_her/her_slk.py). The added attention layer learns one distribution over landmark identities per message and passes the weighted relative position, velocity and word to the listener. When no message has arrived, attention is uniform. The speaker uses the original goal observation. Both agents share the Q-network trunk as in the public trainer.

Each training run uses the same eight JAX keys across all five conditions. Each final evaluation uses 512 episodes per key, with the same initial configurations for normal and shuffled messages. Evaluation uses the current greedy speaker in every condition. A shuffled listener receives another episode’s message. The recorded message-use score is normal success minus shuffled success. Average training success is the arithmetic mean of the 20 equally spaced evaluation success rates.

| Method | Training goal | Listener's training message |
|---|---|---|
| none | Original | Logged |
| canon_none | Original | Current speaker's most probable message for the original goal |
| consistent | HER when selected and available | Sample from current speaker for selected records, keep the logged message elsewhere |
| canon_rel | Same HER rule | Most probable message for selected records, keep the logged message elsewhere |
| canon | Same HER rule | Most probable message for every record's training goal |

The HER probability is 0.8 among eligible records. The speaker's training target, physical trajectories in each replay record and evaluation protocol are unchanged by the message rewrite. As learning proceeds each policy collects its own trajectories. These data estimate the effect of each complete training rule, including changes in the speaker during training.

## Reproduce

From this directory with uv and Python 3.12 available, run the following commands. The trainer declares its dependency versions inline.

```sh
uv run --python 3.12 train.py --seeds 8 --timesteps 10000000 --out rerun-10m.json
uv run --no-project --with matplotlib --with numpy python3 compare.py rerun-10m.json rerun-paired.png
```

The short pilot used the same command with `--timesteps 1000000`. It has a different learning-rate and exploration schedule because the public trainer scales both to the training budget.

## Zero-ratio regression check

With hindsight sampling disabled, the three rules that keep logged messages should agree throughout training. The two rules that canonicalise all originals should also agree, while producing different replay diagnostics from the logged-message rules.

```sh
uv run --python 3.12 train.py --seeds 1 --timesteps 30000 --ratio 0 --out zero-ratio.json
python3 -c "import json; d=json.load(open('zero-ratio.json'))['methods']; assert d['none']==d['consistent']==d['canon_rel']; assert d['canon_none']==d['canon']; assert d['canon_none']!=d['none']"
```

## Question 4. Fixed noisy speaker

The independent three-landmark listener is trained with an on-target HER probability of 0.8, eight paired seeds and ten million environment steps per seed. The speaker names the goal with probability 0.75 and draws uniformly from three words otherwise. Its probability of emitting the correct name is therefore 5/6, including at evaluation. Goal canonicalisation changes only the listener's training word. All four arms continue to collect and evaluate with the noisy speaker. The shared network, including the auxiliary speaker loss inherited from the public trainer, is kept the same in every arm. The fixed speaker's emitted word is independent of this network.

The main comparisons are final success under sampled TCHR versus no HER, and each canonical variant versus no HER. Beating TCHR alone does not establish that a penalty relative to no HER was removed. The script also reports paired differences relative to TCHR and the proportion of replayed words that disagree with their reward goals in the last window. Replay counts include first transitions even though the listener has yet to hear the word at time zero. Uncertainty intervals are descriptive, pointwise percentile intervals from 100,000 bootstrap resamples of the eight seed pairs. They do not treat the 512 evaluation episodes per seed as independent training runs.

To run the experiment and reproduce the paired analysis from this directory:

```sh
uv run --python 3.12 train.py --fixed_speaker 0.75 --ratio 0.8 --seeds 8 --timesteps 10000000 --methods none,consistent,canon_rel,canon --out fixed-q075-10m.json
uv run --no-project --with numpy --with matplotlib python3 analyze_q4.py fixed-q075-10m.json q4-fixed-speaker.png
```

To reproduce the channel checks and exact arithmetic checks for question 5:

```sh
uv run --python 3.12 train.py --fixed_speaker 1 --ratio 0.8 --seeds 1 --timesteps 30000 --methods none,consistent,canon_rel,canon --out perfect-speaker-check.json
python3 verify_q4_q5.py fixed-q075-10m.json perfect-speaker-check.json
```

The [value-error derivation](q5-value-bound.md) defines the target and posterior, proves the bound and gives a counterexample for noisy deployment.

### Observed outcomes

| Listener replay rule | Final success | Mean of 20 evaluation windows | Shuffled-message final success |
|---|---:|---:|---:|
| No HER | 82.84% | 45.27% | 33.25% |
| Sampled TCHR | 71.78% | 46.71% | 28.74% |
| Canonical, relabeled records only | 83.37% | 62.83% | 33.64% |
| Canonical, all records | 83.25% | 64.21% | 33.62% |

Sampled TCHR lost 11.06 percentage points against no HER, with losses in all eight seed pairs. Canonicalising relabeled records regained 11.60 points relative to TCHR (pointwise paired bootstrap 95% interval +7.28 to +16.77). Canonicalising all records regained 11.47 points (+7.20 to +16.60). The final matched contrasts to no HER were +0.54 and +0.42 points. These data support recovery of the observed penalty in this independent attention implementation. Eight paired seeds give limited precision for claims about sub-point advantages. The final evaluation used identical emitted words and goals across arms, with 83.28% matching. The last-window replay mismatch rates were 16.60% for TCHR, 3.36% for canonical relabeled records, and 0% for full canonicalisation. The frozen-target theorem bounds value mixing; this training run did not measure counterfactual per-goal critic values.

## Continuous-message screen and three-batch replication

The continuous TD3 trainer extends the public `rewrite/jaxmarl_her/her_sl_cont.py` at commit `2469a964`. All four arms use three-dimensional messages, on-target sparse HER with nominal probability 0.8 where enabled, and 8 gradient updates per 500 environment steps. The canonical message is the deterministic actor output **before adding exploration noise**. Clipping the noisy output can put probability mass on the boundaries, so "canonical" here means noiseless actor output. Data collection and test-time message generation stay identical in design across arms. The learned policies collect their own trajectories.

The continuous primary endpoint is mean original-goal success at the 20 public-trainer evaluation times (500 steps and then every 500,000 steps, through 9,500,500). The separate 10-million-step test reports final success and success loss under message shuffling. All four methods receive the same 8 seed keys, with 512 final episodes per key. The primary contrasts compare canonical relabeled-only and canonical all with sampled TCHR.

The fixed-speaker replication uses the existing attention trainer with q=0.75, three goals and the original 10-million-step budget. Its primary endpoint is final success. Root seeds 401, 402 and 403 generate three batches of 32 keys. The analysis verifies that the batches do not overlap one another or the initial eight-key screen. It reports the three batches individually, then a pooled mean and a pointwise 95% paired percentile bootstrap interval resampling within each batch. There is no adjustment for testing several contrasts. This experiment assesses recovery of the high-ratio penalty against no HER. It does not evaluate the student's separate goal-trained reference implementation.

The Slurm array runs one pair of method and seed batch per task. Training outputs go to the working directory. After collecting the 16 JSON files, run:

```sh
uv run --no-project --with matplotlib --with numpy python3 summarize_q12.py hyak-q12
```

Continuous-rule regression checks from this directory:

```sh
uv run --python 3.12 continuous.py --oracle_msg --seeds 1 --timesteps 30000 --methods consistent,canon_rel,canon --out oracle-check.json
python3 -c "import json; d=json.load(open('oracle-check.json'))['methods']; assert d['consistent']==d['canon_rel']==d['canon']"
uv run --python 3.12 continuous.py --ratio 0 --seeds 1 --timesteps 30000 --methods none,consistent,canon_rel,canon --out zero-check.json
python3 -c "import json; d=json.load(open('zero-check.json'))['methods']; assert d['none']==d['consistent']==d['canon_rel']"
```

## Results reported in Section 5

The current `rewrite/ONTOLOGY.md` numbers the shared-word, dialogue/hints and dense-reward questions 2, 3 and 4. The fixed-speaker question numbered 4 above belongs to an earlier version of the research notes.

- [Shared words](shared-words/README.md) includes the 96-seed code analysis and the separate 32-seed matched-layout intervention. Six listeners qualified for the two-goal-word endpoint comparison.
- [Dialogue and hints](../open_question_3/README.md) reports the three-turn paired experiment and the single-seed arithmetic pilot.
- [Dense rewards and sparse controls](../../jaxmarl_her/results/dense_chr/README.md) distinguishes future-nearest from on-target relabeling. The paper uses the future-nearest dense results.
- [Recovery](recovery/README.md) includes the split-role reset study, the original shared-network control and the no-relabeling warm start. Per-seed metrics and evaluation geometry are in the production NPZ files. `summary.json` files give final-success contrasts. These archives contain measurements; model weights are separate checkpoints.
