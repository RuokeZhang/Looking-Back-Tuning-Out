# Paired listener and speaker reset after standard HER

This is an independent implementation based on [the upstream trainer at 0daa3ab](https://github.com/myan266/Looking-Back-Tuning-Out/blob/0daa3ab1e1e138050ba203e14d8fa8969cb434dc/rewrite/jaxmarl_her/her_slk.py). The existing switch experiment uses sampled consistent replay (TCHR). Its from-scratch control is in [run_switchctl.sh](https://github.com/myan266/Looking-Back-Tuning-Out/blob/0daa3ab1e1e138050ba203e14d8fa8969cb434dc/rewrite/jaxmarl_her/run_switchctl.sh).

Each seed trains a pair of separate MLPs for 5 million environment steps with standard HER. The published default MLP shares weights across roles. Separate weights permit selective reinitialization and may change how readily the original trap forms. We keep every prespecified seed and report pre-switch behavior. Each of four branches resumes from the same saved replay and weights, with both, either, or neither role reinitialized. Each receives 10 million **additional** steps of canonical hindsight replay. We restart the optimizer and exploration and learning-rate schedules and copy the resulting online weights into the target network in every branch. The prefix follows the first half of the 10M schedule. A fresh 10M CHR pair starts with empty replay. Its initialization and random-number stream match the both-reset arm per seed. The fresh arm has 10M total interactions, and switched arms have 15M total.

Settings are K=3, sparse rewards, radius 0.1, replay probability 0.8, 20 environments per update, minibatch 32, hidden width 64, discount 0.9. Production uses 32 prespecified seed IDs beginning at 2026120500. The smoke test uses a separate seed and time budget. Every seed shares evaluation keys across interventions. The upstream final success metric uses 512 evaluation episodes. `mi` and `curve` contain 20 measurements during each phase. The primary contrast is final task success after listener-only versus speaker-only reset, paired by seed. Report differences and a seed-paired 95% bootstrap interval. Report the other arms and fresh reference alongside this contrast.

For the message intervention, an independent set of 512 ordinary maps establishes the most frequent terminal landmark at the pre-switch checkpoint. Calibration counts credit the nearest final landmark within the reward radius and allow no hit. Flag an undefined habit when counts are zero or tied. On 512 separate matched maps per seed, the listener receives the ordinary speaker message, the speaker's message for an alternative goal from the start, or the alternative message halfway through. Save each terminal distance, each initial landmark distance, both goal IDs, and the speaker's deterministic goal-to-word mapping. Geometry distinguishes nearest-landmark behavior from a fixed-index preference. For a disjoint habitual-versus-alternate analysis, use different words, alternate goals distinct from the pre-switch habit, and report overlap and eligibility counts. Record unchanged-word pairs separately. Use the `ordinary` rollout on the same map as the control.

## Reproduction

Obtain `her_slk.py` at the commit above, then run `patch her_slk.py < recovery.patch` in the experiment directory. Install the dependencies in the upstream-compatible Python 3.12 environment (`jax[cuda12]==0.4.38`, `jaxmarl==0.2.0`, `flax==0.10.4`, `optax==0.2.4`). `bash launch.sh` runs the numerical smoke test before launching the study. Each seed group writes a full prefix checkpoint, final parameters for each arm, per-seed metrics, and raw geometry. Completed arm files are atomic and a restarted process skips them. The `DONE` marker is written after every arm completes.

## Shared-network controls

`shared-mlp` contains the original shared Q network, 32 paired seed IDs, and the 512-layout endpoint evaluation per seed. The `production` directories contain per-seed arrays in batches of four. `keep` denotes 10M steps of CHR after the 5M prefix. `fresh` denotes 10M total steps of CHR from initialization. The `unrelabeled` control uses the same initialization, rollout keys and replay capacity as the standard prefix. It retains original rewards throughout its first 5M steps. Both warm starts restart the optimizer and schedules at the switch, retain the replay buffer and synchronize the target parameters. All paired contrasts use the same seed IDs and evaluation layouts. The reported intervals resample the 32 seed pairs. The intervention changes the entire pretraining rule, including the trajectories it induces.

From `shared-mlp`, run the following commands on a CUDA device in the environment listed in `../vast-64310933/environment.txt`.

```sh
python3 run.py --seed 2026120500 --seeds 32 --phase-size 4 --prefix-steps 5000000 --timesteps 10000000 --output-dir production
PYTHONPATH=. python3 unrelabeled/run.py --seed 2026120500 --seeds 32 --phase-size 4 --prefix-steps 5000000 --timesteps 10000000 --output-dir unrelabeled/production
python3 summarize.py
python3 unrelabeled/compare_control.py
```
