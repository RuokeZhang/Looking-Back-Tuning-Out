# Second search — learned training rules

Each of 30 live Codex rounds writes JAX code for choosing the reward goal in replay and calculating the training loss. The loss can query the same observed action under all eight canonical messages. Generated code uses a restricted numerical interface. Each proposal sees development results from prior successful rounds. Duplicate or invalid proposals receive repair feedback. We fix the simulator, speaker/listener architecture, action selection at evaluation, rollout exploration (30% uniform scripted destinations), environment budget (10M steps per seed) and evaluation protocol. Computation per training update can vary. The prior six-parameter search is archived separately.

Use the previous adaptive-search trainer as the starting point, apply algorithm.patch, and place the resulting her_slk.py beside rules.py, judge.py and search.py. In a fresh working directory with an authenticated Codex CLI, CUDA JAX and the recovery environment, run `JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u search.py`. The controller uses gpt-6.2-astra at xhigh. It writes incremental records to state and raw arrays to results. The GitHub archive maps them to results and worker/results respectively.

The reference uses canonical replay, original-goal classification and displacement regression at weight 0.1 each. All candidates share development seeds 2026122000 through 2026122007. After round 30 the highest-scoring candidate is frozen and compared with the reference on 32 new paired seeds starting at 2026122200. The final report uses a paired percentile bootstrap over seeds with 100,000 resamples. Round selection uses only development success. Message-shuffle scores are diagnostic.

The original 20-round controller completes its scheduled confirmation on seeds 2026122100–2026122131. The extension then resumes from the saved development proposals and scores, excluding all confirmation results from the proposer history. It adds rounds 21–30. The unsuffixed summary reports the original 20-round result. Files ending in _30.json report the 30-round selection and a fresh paired confirmation. Both sets of raw confirmation files are keyed by their distinct seed blocks.

## Additional paired comparisons

The three highest development means from rounds 1–20 were rounds 10, 18 and 5, in that order. We selected the additional two before the round 10 confirmation finished. Run `python3 -u top_three.py` in the worker directory with the original 20 development records and first reference and candidate confirmation files. It reuses the original reference and round 10, then evaluates rounds 18 and 5 with the same 32 held-out seeds (2026122100 through 2026122131). The driver checks the rule signatures, seed IDs, layouts, goals and scores against the raw arrays. The summary reports paired mean differences and unadjusted percentile intervals from 100,000 seed bootstrap draws. These comparisons are exploratory. The separate round 30 selection uses development scores only.

The additional holdout arrays are in worker/results/round_18 and worker/results/round_05 with filenames starting at 2026122100. The first holdout's baseline and round 10 arrays use confirmation_reference and confirmation_candidate. See results/top_three.json for all six paired contrasts.

## Post-search ranking ablation

After the round-30 holdout, run `python3 -u ablation.py --k 3` and `python3 -u ablation.py --k 8` on the same worker. Six arms share 32 new seeds within each task (starting at 2026122300 and 2026122400, respectively), matching initial layouts and task goals. Each seed gets 10M steps. The first four arms use ordinary exploration and no auxiliary goal loss. They form a two-by-two comparison of action and message ranking. The last two arms use original-goal supervision and 30% uniform scripted exploration together, with and without both ranking terms. The script uses round 5's exact loss terms, adapting only the landmark count. The extra heads are inactive in the first four arms. Reported contrasts are paired percentile bootstrap intervals, without multiplicity correction. The guided arms do not separate the effects of exploration and supervision.

## Message interventions on the first holdout

Run `python3 message_analysis.py > results/message_analysis.json` in this directory using the downloaded worker arrays. The comparison uses the same 32 seeds across the reference and rounds 5, 10 and 18. All four train with original-goal supervision and scripted exploration. The reference omits ranking. Each evaluation condition has 512 episodes per seed. The two timing probes use different evaluation samples, paired across arms within each probe. The reported intervals are exploratory paired seed bootstraps with 100,000 draws.

| Arm | Success (%) | Shuffled (%) | Alternative goal from start (%) | Alternative goal after midpoint switch (%) | Original goal after switch (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 34.66 | 4.81 | 34.77 | 23.21 | 1.07 |
| Round 5 | 45.76 | 6.23 | 45.33 | 28.89 | 1.09 |
| Round 10 | 46.39 | 6.33 | 45.52 | 29.87 | 1.07 |
| Round 18 | 46.95 | 6.34 | 47.34 | 30.79 | 1.18 |

Round 10 increased the intact-minus-shuffled success gap by 10.22 percentage points (95% interval 6.33 to 13.98). This measures sensitivity to the message. The reference and round 10 averaged 7.72 and 7.69 distinct greedy words for eight goals. In the 21 seeds where all four speakers had eight distinct words, round 10 reached the switched target more often than the reference in all 21 pairs. This subset conditions on a post-training outcome and serves as a descriptive check only.

For round 10, the improvement in reaching an alternative goal was 10.75 points when its message was sent from the start and 6.66 points when the speaker switched halfway through. The difference in gains was 4.09 points (95% interval 2.01 to 6.26). Timing changes the time available for navigation and the listener's position and velocity. These measurements cannot isolate the effect of reinterpreting a message. Endpoint indicators for the two landmarks can overlap. Using their marginal rates bounds the fraction ending at neither after the switch between 69.06% and 70.13% for round 10. The saved aggregates cannot distinguish paths ending elsewhere from timeouts short of the new goal.

## Opening-move follow-up

Run `python3 -u top_three.py --round-22` on the worker. This exploratory comparison reuses the first 32 confirmation seeds after results for earlier methods were known. It compares round 22 against the original reference and round 10, leaving the final 30-round holdout separate. In round 22 only the pre-message TD target averages over the eight canonical goal targets.

### Paired follow-up to rounds 22 and 29

Run `python3 -u combine.py` in the worker directory with the 30-round search state available. Round 31 is a separate follow-up excluded from the 30-round selection. It changes only the listener TD target before a message arrives, retaining round 29's action-value and spatial corrections. Both methods use K=8 and seeds 2026122200–2026122231, disjoint from development and the first holdout. If round 29 wins the search, reuse its confirmation. Compare final success using 100,000 paired bootstrap draws over seeds. This comparison shares the second holdout with the search winner evaluation.
