# Choosing a second direction and balancing HER minibatches

All training and simulation require CUDA and PyTorch (recorded on an RTX 5090 with PyTorch 2.11.0). Run in this directory. The JSONL files contain the original Balerion outputs.

```sh
python run.py > results.jsonl
python retry.py > retry.jsonl
python stratified.py --batch 64 --steps 1024 --seeds 12 > stratified.jsonl
python stratified.py --batch 32 > stratified32.jsonl
python stratified.py --first-seed 710823 --seeds 32 > confirmation.jsonl
python stratified.py --first-seed 710823 --seeds 32 --ordinary-only > ordinary.jsonl
python variance.py > audit.jsonl
python report.py
python plot.py  # optional, requires matplotlib
```

## HER minibatches with the same expected exposure

On each noisy car, arm and gate task, 384 behavior episodes supply a fixed pool of 32,768 labeled transitions. Each row independently has probability 0.8 of receiving an achieved future goal. All three TD3+BC policies share the pool, initialization, 64-row batch budget, target noise, and paired evaluation on 2,048 fresh episodes. We record discounted first-hit return times 100 at 512 and 1,024 critic updates.

The independent control samples with replacement. The unsorted control draws once per equal-size block of the original randomly generated pool. The proposed sampler first sorts on the hindsight-or-original goal hit and the binned action (eight bins per coordinate), then draws once per block. A random permutation assigns blocks to batch slots. Each row has the same selection probability under all three rules. The sampler needs no additional critic calls or simulator queries. Labels are generated once for this offline experiment.

At six separate checkpoints per task, we enumerate the additive last-layer actor gradients with a fixed Q normalization. For B equal-size blocks and block means mu_b, stratification removes Cov(mu_b)/B from the covariance of the independent minibatch mean. The audit reports the removed share of the covariance trace. It also estimates the squared distance to the full-bank, final-layer Adam step over 4,096 minibatches per sampling rule, using the checkpoint optimizer state and recomputing the Q normalization in each batch. This identity concerns gradient estimation. Adam, the sample-dependent Q normalization during training, and physical task return are measured separately. Stratification itself is an established technique. [Daley, Hickert and Amato (AAMAS 2021)](https://arxiv.org/abs/2102.11319) study a different replay distribution to correct multiplicity bias.

The 12-seed run was exploratory. After seeing its 64-slot result, we fixed the same sampler and ran a separate 32-seed test at that batch size with original-only replay as an additional comparator. The principal replication comparison is the equally weighted mean over the three tasks at step 1,024. Intervals use paired training seeds as units. The task list is fixed.

## What the variance identity implies for return

For additive per-row gradients, each batch rule has the same mean. Let S denote the covariance of the block means under a uniform block draw. The ordered sampler removes S/B from the covariance of the batch mean. For an affine gradient step with learning rate eta and quadratic original-task return with Hessian H, the improvement in expected return over independent sampling is exactly -eta^2 trace(H S)/(2B). Sorting is beneficial when the removed noise lies predominantly in directions of negative return curvature. Near a saddle, removing noise in an escape direction can instead hurt. This is a statement about one quadratic-objective update. The neural training experiments measure multi-step behavior separately.

## Two-direction docking comparisons

The original socket angle is uniform over a half-circle and hidden from the proposals. At a stall the search uses up to two candidate lines and an incumbent. Four axes from the original docking gradient signs define the discrete bank (horizontal, vertical, and both diagonals). These are normalized parameter-space proposals. The experiment does not differentiate through replay records. Independent continuous directions and their orthogonal partners are controls.

The first experiment estimates symmetric return differences at probe radius 0.1 with 32 antithetic disturbance draws and both sockets. It commits a 0.005 displacement if the highest measured curvature is positive, then takes 127 ordinary Adam steps. All tested search rules share the measurements' randomness. Even the ordinary control idles on the intervention slot in this assay. The second experiment counts all 128 training slots. It uses a gradient secant after the first perturbation to decide whether to replace it with an independently drawn or perpendicular direction. Ordinary Adam and a blind one-shot perturbation receive the same step budget. Evaluation uses four seeds of 2,048 paired paths per setting. The two experiments have different ordinary-update schedules and must be compared within assay.

## Keeping only successes

```sh
python stratified.py --success-only --first-seed 710823 --seeds 32 --batch 64 > success.jsonl
python success_report.py
```

The immediate-hit filter retains a row only if its next state satisfies its stored goal (which can be an original or hindsight goal). The successful-episode filter keeps every sampled row from a behavior episode that reached its originally assigned goal at least once after reset, including rows before and after the first hit. Both sample uniformly with replacement from their retained rows. They use the same labeled bank, initialization, 1,024 critic updates and evaluation episodes as the archived balanced-HER replication. Reported intervals pair training seeds. Conditioning changes both coverage and training-target frequencies. In this TD3+BC implementation every immediate hit has a zero critic target and no bootstrap term.
