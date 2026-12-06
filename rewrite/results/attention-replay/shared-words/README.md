# Shared words and listener decisions in eight-goal canonical replay

## Success and message use

In the authors' 96 eight-goal CHR runs, listeners whose speakers shared a word across goals succeeded in 56.0% of final evaluation episodes. Listeners with a distinct word for each goal succeeded in 67.7%. All runs used a learned speaker, an attention listener, sparse rewards, 10 million environment steps and relabeling probability 0.8. Three root seeds supplied 32 initialization keys each.

The primary classification uses `final.distinct_msgs`. At the end of training the evaluator presents each of the eight goals to the speaker and counts the distinct highest-scoring words. Mean success weights training seeds equally. Each seed contributed 512 evaluation episodes per condition.

| Final code | Seeds | Intact success | Shuffled success | Drop |
|---|---:|---:|---:|---:|
| At least one shared word | 25 | 56.03% | 12.87% | 43.16 pp |
| Eight distinct words | 71 | 67.67% | 12.73% | 54.94 pp |

The intact-success gap was 11.63 percentage points (95% percentile bootstrap interval 5.73 to 17.38, resampling seeds within root and group 20,000 times). The gaps for the three roots were 8.9, 8.7 and 17.7 points. Group membership was determined after training, so joint learning quality can contribute to the association. Relative to TCHR on matched seeds, CHR gained 21.6 points in the shared-word group and 29.5 in the distinct-word group.

Final codes with 5, 6, 7 and 8 words occurred in 2, 4, 19 and 71 seeds. Their respective mean success rates were 53.7%, 40.7%, 59.5% and 67.7%. The two smallest groups provide little evidence about a monotonic trend.

An earlier calculation inferred the code from each goal's modal word in the final logging window. No row had a tied mode. This gave 27 shared and 69 distinct codes with mean success of 55.71% and 68.13%. Two speakers whose final window showed a shared word used eight distinct words at the final evaluation.

## Decision value under ambiguity

The logs record the final vocabulary size and windowed goal–message counts. We reconstructed the identity of each goal's word from the last window. Under a uniform goal prior, MAP selects the most probable goal and breaks ties uniformly. Bayes maximizes the posterior probability of a goal multiplied by its travel discount.

Using the paper's scripted navigator in the eight-goal environment, we measured the time to first reach each landmark on 4,096 new layouts. The full reward was 1 and the per-step discount was 0.9. All landmarks were reached within the 25-step horizon. Each channel used the same layouts. Values integrate over the goal–word distribution and average over layouts and seeds.

| Reconstructed channel, 27 shared-word seeds | MAP value | Bayes value | Gain |
|---|---:|---:|---:|
| Deterministic window modes | 0.29366 | 0.30568 | 0.01203 |
| Same code with 5% uniform exploration | 0.28115 | 0.29289 | 0.01173 |
| Empirical window frequencies | 0.28092 | 0.29218 | 0.01126 |

For the deterministic distinct-word codes, both decision rules scored 0.34851. For deterministic shared words, breaking posterior ties in favor of the nearer goal recovered the full Bayes gain. Estimated near-ties in the empirical channel are sensitive to finite counts and policy drift. The values are normalized discounted rewards. The following behavioral intervention separately measures the decisions of trained listeners.

## Paired landmark swaps

We retrained the 32 root-0 seeds on Hyak L40S GPUs (job 43739197), each for 10 million environment steps, and read the greedy code from each frozen model. Each of four shards saved eight sets of weights. Hardware and batch-dependent numerical differences can affect which words survive training.

For each word shared by exactly two goals, the frozen listener saw 512 fresh layouts, each in two arrangements. We exchanged only the coordinates of the two candidate landmarks. The listener start, other landmarks, message, communication delay and simulation keys were matched. The near goal had the shorter scripted travel time. We excluded equal travel times, unreachable candidates and overlapping target regions. The listener acted greedily and could not observe the true goal.

The primary measure was the near minus far endpoint rate over all eligible trials, including trials reaching neither goal. For a control we repeated the layouts with the lowest-index singleton word for another target when available. A positive near advantage can partly reflect the greater difficulty of reaching a distant target. A secondary directional measure scored the first six steps for layouts with an angular separation above 60 degrees and a start outside both target regions.

Each eligible word received equal weight within its training seed, then eligible seeds received equal weight. Six of the 32 seeds had a two-goal word. All six favored the nearer target. Endpoints were near in 72.29%, far in 7.69%, and neither in 20.02% of trials. The near-minus-far difference was 64.60 points (descriptive 95% seed bootstrap interval 42.46 to 80.34). In 66.35% of paired layouts the listener reached the nearer position under both identity assignments. Changing to the control word reduced the near-minus-far advantage by 56.67 points. These observations describe distance-sensitive behavior in the six qualifying listeners.

## Reproduction

Use the training dependencies of upstream commit `329819d`. From this directory run the following, setting `trainer` to the upstream `rewrite/jaxmarl_her` directory. The GPU probe accepts `--shard 0` through `--shard 3`.

```sh
python3 analyze.py "$trainer" analysis.json
python3 probe_listener.py --trainer "$trainer" --output /tmp/chr-swap-smoke --count 2 --timesteps 30000 --layouts 32
python3 summarize_probe.py hyak-results
```

[Source logs](https://github.com/myan266/Looking-Back-Tuning-Out/tree/329819d/rewrite/jaxmarl_her/results/canon_rep) · [Final code evaluation](https://github.com/myan266/Looking-Back-Tuning-Out/blob/329819d/rewrite/jaxmarl_her/her_slk.py#L206-L210) · [Travel-time model](https://github.com/myan266/Looking-Back-Tuning-Out/blob/329819d/rewrite/jaxmarl_her/prop2_geometry.py) · [GPU probe summary](hyak-results/summary.txt)
