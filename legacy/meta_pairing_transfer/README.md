# When should a teacher choose a cancelling pair?

We keep the four hindsight gradients and the three possible partitions fixed. Each partition gives every label the same exposure. Only the requested docking sockets rotate and change offset. One partition pairs opposite gradients, leaving the policy where it started. At offsets at or below 1 the midpoint already maximizes original return.

![Return at held-out angles for four socket offsets](spacing.png)

The comparison uses 12 seeds per training regime, 240 Adam updates per seed and training batches of 64. The original teacher trains at offset 1.4. Its counterpart cycles through 0.7, 0.9, 1.3, 1.5, 1.8 and 2.0 with the same update count. Both see 16 training orientations. Tests use 16 intervening orientations with 128 probe realizations each. The five probe policies share 2, 8 or 32 disturbance draws (10, 40 or 160 reward evaluations). Training always uses 32 draws. Figure bars show one standard error across training seeds. The strongest fixed partition is evaluated in hindsight and the oracle can change partitions for each test task. One point is 0.01 expected reward.

With 32 draws, broadening training takes the offset-0.8 return gain from −3.183 to 0.000 and the 1.9 gain from 2.798 to 2.957. At the boundary (1.0) the diverse teacher still loses 0.077. At 0.8 with just two draws it loses 0.459. The six-offset training intervention was chosen after observing the first transfer sweep and is exploratory.

For pendulum we train a new teacher for the same one-step objective. It chooses ascending or reversed rank matching of the two phase-specific torque gradients on reflected replay trajectories. The teacher sees a contrast of four exact original-task return probes at diagonal torque offsets of magnitude 0.15 per coordinate. The test mixes the original hanging and upright reset distributions. Per seed, 24 replay banks with eight mixture weights train the teacher. Another 24 banks with seven interleaved weights test it. Each bank has 16 independent trajectories plus reflections. The candidate policies are scored under the exact reset distribution. The learned rule scores −0.760, uniform choice −1.036, and the best fixed pairing and task-aware oracle both −0.759 points. These tests force one of two pairings. Staying would score zero. There is no measurable headroom for task-dependent pairing on these mixtures; the probes here are exact, unlike the sampled docking probes.

## Reproduce

Use Balerion or another CUDA PyTorch system. Matplotlib and NumPy are needed for the figure. Run from this directory.

```sh
python3 run.py > dock.jsonl
python3 run.py --diverse > diverse.jsonl
python3 pend.py > pend.jsonl
python3 summarize.py
MPLBACKEND=Agg python3 plot.py
```
