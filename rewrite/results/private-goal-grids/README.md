# Private-goal grid experiments

These are controlled tasks derived from [Moving AI MAPF maps](https://movingai.com/benchmarks/mapf/index.html) and MiniGrid geometry. They are not official MAPF or MiniGrid benchmark scores. Only the listener moves. A fixed speaker sends a unique symbol for one of four equiprobable private destinations. MiniGrid doors are treated as open. Each seed trains and tests on its own fixed start and layout. No unseen-layout transfer is claimed.

Training uses 32 paired seeds per map, 1000 updates, 32 episodes per update and 1024 replay transitions per update. A first arrival at any destination terminates the episode. Timeout scores zero. Standard HER reassigns 80% of eligible samples to the reached destination and keeps the message. CHR also corrects the symbol. All four original goals are evaluated greedily. The independent-message expectation is the probability of reaching any destination divided by four. Constant counts cases where all four symbols lead to the same non-timeout destination.

The primary distances are 4, 6, 8 and 10 steps with a 24-step horizon. After observing near-perfect no-HER scores, the exploratory hard run uses distances 6, 10, 14 and 18 with a 32-step horizon. All goals are checked for reachability without crossing another goal. Hard layouts may have different starting points and goal placements.

Use the Overcooked pilot JAX environment on Tillicum and run these commands in its working directory with the grid scripts present.

```bash
mkdir -p maps
curl -fsSL https://movingai.com/benchmarks/mapf/mapf-map.zip -o maps/mapf-map.zip
echo '9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288  maps/mapf-map.zip' | sha256sum -c -
sbatch grid.sh
sbatch mini.sh
sbatch hard.sh
```

## Held-out map pilot

Run `sbatch transfer.sh` after preparing the same map archive and JAX environment. The four training maps supply 512 layouts each. Four different maps supply 64 layouts each. All layouts are shared across eight learning seeds. Positions, destination order and starts vary. Destinations have feasible shortest paths of 5, 8, 11 and 14 steps. The first arrival terminates play. The horizon is 32.

The listener receives a local 5 by 5 occupancy patch and relative coordinates of all candidates. A learned 4 by 4 association matrix turns a fixed speaker symbol into attention weights over the candidates. The Q network sees the weighted offset and its sign. The decoded reference uses the true one-hot correspondence with no HER. This reference has privileged decoding, not an optimal path planner. The three learned variants share the training budget (800 batches of 64 episodes, eight updates per batch). Evaluation enumerates all four messages. Entries are fractions by seed and held-out map. This is an exploratory transfer screen under a different representation and training regime from the tabular runs.

## Ranking transfer pilot

Run `sbatch r29.sh` or `env/bin/python3 -u transfer.py --r29` in the prepared environment. This adapts round 29 to a fixed one-symbol-per-target speaker without scripted exploration or a learned speaker loss. All three arms supervise the association logits and the predicted spatial offset. Mean success across eight paired seeds and four development maps was 35.99% with auxiliary supervision, 44.52% with ranking, and 35.34% with ranking plus wrong-arrival correction. Ranking improved seven of eight seeds over auxiliary supervision alone. The maps have informed model selection and should be treated as development data. Per-seed results are in `r29_results.json`.
