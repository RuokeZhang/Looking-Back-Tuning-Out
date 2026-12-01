# Walking With Others — learned-critic and language-model experiments

The appendix's controlled continuous-action examples predict a cliff in the existence of an improving grouping. The analytic figure enumerates the possible label counts for each group size. It is separate from the planned empirical figure.

    python3 plot_exact_cliff.py

## CUDA experiments

Requirements are CUDA-enabled PyTorch, Transformers for the language model, and Matplotlib with NumPy for the plots. The language model weights download from Hugging Face on first use. These two experiments fail immediately without CUDA. On an RTX 2080 Ti, the language model backbone loads in FP16 and the output adapter and scoring use FP32. Use a CUDA-enabled PyTorch wheel with support for compute capability 7.5. Each experiment was run on a single Hamachi RTX 2080 Ti with 11 GiB.

    python3 learned_critic_groups.py --out control.json
    python3 lm_groups.py --out language.json
    python3 lm_groups.py --radius .10 --out language_radius10.json
    python3 lm_groups.py --task copy --out language_copy.json
    python3 lm_groups.py --task copy --radius .10 --out language_copy_radius10.json
    python3 plot_empirical_groups.py control.json --out learned_grouping_hamachi.png

A CUDA smoke test before the full runs:

    python3 learned_critic_groups.py --tasks arm --seeds 1 --checkpoints 4 --episodes 16 --batch 16 --audit-episodes 32 --partitions 4 --out control_smoke.json
    python3 lm_groups.py --seeds 1 --train-steps 4 --partitions 4 --out language_smoke.json

## What the GPU experiments test

**Control.** Fit ordinary future-HER TD3+BC policies and twin critics on separate replay logs for noisy continuous arm and gated navigation. At 4,000 and 16,000 critic updates, freeze one checkpoint and compare one final-layer actor SGD step from a common candidate pool. Ordinary replay, independent pure future relabels, a random partition using each relabel once, and a curvature-selected partition use the same update scale within each checkpoint. The latter two preserve row frequencies and the mean step exactly. The learned critic proposes directions and ranks partitions by the symmetric second difference of original-goal critic value on a separate replay probe. In deployment each group is sampled from its partition following a uniform slot permutation. Actual expected original-task return is measured with shared fresh physical rollouts. The selector sees none of the rollout results. The code records a simultaneous confidence check across the six group sizes against the incumbent and an actual ordinary replay update, plus norm and timing diagnostics. The heuristic is a learned curvature proxy. These ordinary training checkpoints have no exact stationarity guarantee.

**Language model.** Freeze the Transformer in SmolLM2-135M, train a 320-parameter output adapter to predict the last digit of a sum, and log sampled digits in the original task. A sampled digit supplies the alternate goal of emitting a digit with its parity or its residue modulo five. Compare ordinary on-policy score gradients and hindsight proposals in the same output-adapter space. Fit uses 640 unique unordered operand pairs. Selection uses a separate 256 pairs and scores a symmetric second difference in the original task's probability of correctness. The locked 512-pair test set measures expected and greedy correctness under constrained decoding over ten digit tokens. This is a small language-model fine-tuning test of the grouping mechanism. It uses an exact reward on the restricted output space and has no learned critic. The follow-up option --task copy changes the original goal to copying a marked digit. The four LM runs use the same frozen backbone revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, PyTorch 2.11.0+cu130, Transformers 4.57.3 and FP16 backbone weights.

**Figure.** Group sizes are 1, 2, 3, 4, 6, and 8 from the same pool of 24 examples. A group is counted as good if its held-out mean exceeds both staying and the mean ordinary replay policy by at least 0.5 return points. This frequency is descriptive. The confidence band resamples independent training seeds, keeping a seed's checkpoints together. The separate control audit estimates whether the mean selected policy passes both comparisons simultaneously. To measure availability as well as performance, follow a fixed-bank result with multiple new banks per checkpoint before claiming an empirical cliff.

## Recorded results

The Hamachi traces are control_hamachi.json, lm_hamachi.json, and multiple_relabels_hamachi.json. The latter contains 65,536 independent buffers for each combination of minimum group size and trajectory count. To reproduce the measured control figure directly, run:

    python3 plot_empirical_groups.py control_hamachi.json --out learned_grouping_hamachi.png

The control program supports sharding by --tasks, --seeds, and --seed-start; the per-task seed is independent of how tasks are split across devices. The published actor-critic data contain exactly two checkpoints per seed.
