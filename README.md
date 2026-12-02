# Walking With Others

This reproduces the one-step original-goal return experiments in *Walking With Others: Choosing Which Hindsight Goals to Learn From Together* The experiments use exact critics and controlled policy checkpoints. The scripts require a CUDA GPU and will stop if CUDA is unavailable. The recorded runs used an NVIDIA RTX 5090 and PyTorch 2.11 with CUDA (each reference JSON records the runtime version). NumPy and Matplotlib are needed for plotting.

From the repository root, after activating a CUDA-enabled PyTorch environment, run:

```sh
python3 docking.py > docking.rerun.json
python3 audit_pairs.py > audit_pairs.rerun.json
python3 sequential_cuda.py > sequential_results.rerun.json
python3 pendulum_stationary.py --seeds 12 --trajectories 32 --output pendulum_stationary.rerun.json
python3 plot_docking_pairs.py
python3 plot_coverage.py
```

The plotting scripts read the included reference JSONs. To plot a rerun, replace the matching reference JSON with its rerun counterpart. The docking files report all eight socket spacings and the independent Hoeffding and empirical Bernstein audits. The sequential script reports 65,536 independent replay buffers per design, with both future and final relabeling. The pendulum run uses 32 independent exploratory trajectories and their reflections per bank. The return, reset distribution, and 16-step horizon are specified in the script. The exact-critic gradients and simulation are float64. The scripts do not fit a critic or claim convergence of a full HER training run.

`sequential_notes.md` records the trajectory and relabel selection law used in the probability calculation. The archived JSON files contain the per-design and per-bank outputs, including the seeds.

To redraw the opener, run `python3 plot_saddle.py`. To get the exact slide-derived figure included in the paper, use the JavaScript version from the repository root with Node.js and Sharp 0.34, installed locally. It reads the same recorded docking results.

```sh
npm install --no-save sharp@0.34
node plot_saddle_slide.mjs
```

## Learned critics and small language model

See [the Hamachi experiments](LEARNED_CRITIC_AND_LM.md) for commands and recorded results.

## Three or more relabels

Run the CUDA checks for minimum group sizes of three, four, and six:

    python3 multiple_relabels_cuda.py --buffers 65536 > multiple_relabels.rerun.json

The appendix gives exact predictions for the policy updates and for coverage of the necessary labels. The [Hamachi GPU result](multiple_relabels_hamachi.json) records 65,536 banks per design.

## Learning which hindsight goals to batch

The [rotated docking experiment](meta_pairing/README.md) trains a teacher on the student's return after one replay update. The [transfer experiments](meta_pairing_transfer/README.md) vary socket spacing, feedback budget and pendulum reset distribution. Both directories include the CUDA programs, commands and results from each seed.

[Whole-batch, near-stationary, Adam and direct-search controls](whole_batch_audit/README.md) report the actual displacement after the optimizer step.

[Adam batch counts and saddle escape](count_sampler/README.md) includes the independent-label baselines, controls, recorded GPU outputs and reproduction commands.

[Balanced HER training](count_sampler/partner_search/README.md) reports a 32-seed replication with noisy gate, arm, and car control, and includes paired baselines and optimizer diagnostics.
