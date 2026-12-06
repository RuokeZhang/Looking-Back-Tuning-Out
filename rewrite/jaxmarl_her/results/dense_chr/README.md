# CHR controls and dense reward

All paths below are relative to the root of the [paper repository at 329819d](https://github.com/myan266/Looking-Back-Tuning-Out/tree/329819d). The results use the authors' training logs and code.

## Sparse controls table

`controls.patch` adds CHR to the table generator and its generated LaTeX. The source is `rewrite/jaxmarl_her/results/canon_rep/mlp_K3_s0.json`, method `canon`. This is the discrete speaker–listener task with a learned speaker, MLP listener, three goals, root seed 0 split into 32 training seeds, 10 million training steps per seed and a relabeling probability of 0.8. The authors' generator reports the mean final success and its standard error, the mean decrease in success after shuffling messages, and the mean replay mutual information in bits in the last evaluation window.

| Method | Final success ± SE | Success decrease after shuffling | Replay I(K;M), bits |
|---|---:|---:|---:|
| TCHR | 0.508 ± 0.024 | 0.307 | 1.29 |
| CHR | 0.596 ± 0.024 | 0.391 | 1.58 |

## Dense reward in two-way Reference

The archived `rewrite/jaxmarl_her/results/canon_rep/ref_dense_mistake/` runs rewarded proximity continuously while allowing hindsight relabeling only when an agent subsequently came within the target radius. In the main dense experiment, an agent can relabel to the landmark nearest to it at a randomly sampled future step. This difference changes the training data even at the same nominal relabeling ratio.

| Root seed | Training seeds | No HER return | TCHR return | CHR return | Paired CHR − TCHR |
|---|---:|---:|---:|---:|---:|
| 0 | 32 | −48.85 | −31.73 | −20.81 | +10.92 |
| 1 | 32 | −48.18 | −31.25 | −22.22 | +9.03 |
| 2 | 32 | −48.18 | −35.01 | −22.11 | +12.90 |

Across 96 paired seeds, CHR improved mean final return by 10.95 over TCHR under on-target relabeling (approximate 95% normal interval 8.83 to 13.07). Larger returns are better. This retrospective comparison uses the archived data once per method and seed. The root-0 CHR and control records are stored in separate files.

Under the main table's nearest-future relabeling rule, the completed CHR run (root 0, 32 seeds) achieved a mean final return of −19.88. The authors' matched TCHR and no-HER baselines in `results/S_ref_dense_r0.8.json` achieved −31.16 and −48.07. The paired CHR improvement over TCHR was 11.28 (approximate 95% normal interval 8.69 to 13.88). The raw CHR results are in `reference-canon.json`.

The following command reproduces the Reference run from `rewrite/jaxmarl_her`. The discrete and continuous speaker–listener rows in the main dense table are separate experiments.

```sh
python3 her_ref.py --reward dense --ratio 0.8 --layers 4 --ps 0.1 --seeds 32 --seed 0 --timesteps 10000000 --methods canon --out reference-canon.json
```

To reproduce the archived analysis from the paper repository root, run the first command with the path to the supplied analysis script. The second command also reports the main-table comparison using the saved CHR run.

```sh
python3 /path/to/reference_summary.py rewrite/jaxmarl_her/results
python3 /path/to/reference_summary.py rewrite/jaxmarl_her/results --standard-chr /path/to/reference-canon.json
```

## Dense speaker–listener runs

Both runs use root seed 0 split into 32 keys, 10 million steps per seed and the main table's dense reward and future-nearest relabeling rule. The discrete run uses the paper's IQL listener and bandit speaker. Apply `discrete-canon.patch` from the repository root to enable CHR in `her_sl.py`. It uses the speaker's greedy message for the replay reward goal on every sample. The continuous run uses the published TD3 trainer's `canon` method with 8 gradient steps per 500 environment steps.

From `rewrite/jaxmarl_her`, using the directory containing the supplied patch as `output_dir`, reproduce the runs and compute the table with:

```sh
python3 her_sl.py --seed 0 --seeds 32 --timesteps 10000000 --reward dense --radius 0.1 --ratio 0.8 --layers 4 --hidden 64 --mixer iql --speaker bandit --ps 0.1 --speaker_eps_frac 0.1 --methods canon --out "$output_dir/discrete-canon.json"
python3 her_sl_cont.py --seed 0 --seeds 32 --timesteps 10000000 --reward dense --radius 0.1 --ratio 0.8 --ps 0.1 --grad_steps 8 --hidden 128 --methods canon --out "$output_dir/continuous-canon.json"
python3 "$output_dir/speaker_listener_summary.py" results
```

The comparison uses final returns from `S_sl_dense_r0.8.json` and `S_cont_dense.json` with the same seed split. It reports means, standard errors, and within-seed CHR gains over TCHR with approximate 95% normal intervals.
