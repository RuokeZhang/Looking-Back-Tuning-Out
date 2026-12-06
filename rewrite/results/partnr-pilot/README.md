# PARTNR object-selection pilot

This diagnostic uses PARTNR episode metadata. It does not measure end-to-end PARTNR-Dialog performance. No LLM, navigation policy, manipulation or human dialogue is evaluated.

For each eligible episode, sample three objects with distinct singleton categories and use their centered horizontal coordinates scaled by 1/5. Exclude validation scenes used for training and categories outside the training vocabulary. The speaker sends a category via LLawCo TalkSkill. The listener sees learned category embeddings and positions. Messages and uniformly sampled actions are synthetic. All three goals are evaluated. The message control cyclically shifts the three predictions.

Each seed reuses initialization and offline behavior draws across four nested variants. The base uses 80% hindsight relabeling, corrected messages and a shared spatial auxiliary objective. Ranking adds action and message margins. Value additionally penalizes overvalued wrong choices under the original message. Both adds the round 29 spatial half-plane penalty. This one-step adaptation omits multi-step bootstrapping, learned communication, landmark balancing and online feedback. It cannot establish a communication trap.

Run from the directory containing the LLawCo checkout and these scripts. Use Habitat-Sim 0.3.3 headless with Bullet for the first two checks and PyTorch with CUDA for the last.

```bash
python3 -u smoke.py
python3 -u recheck.py
PYTHONPATH="$PWD/llawco/LLawCo_partnr" python3 -u object_pilot.py
```

LLawCo revision 0f08a418295840829b9e5aa012ab562912298363. HSSD partnr revision bdc2c6c1e2e96e5ab690e9a8555ebf1a16d39632. PARTNR episodes revision c6cffbdd82691c2f4240b75aa5289cd9efd0a32b. Follow LLawCo installation instructions for data paths. Each result pair contains accuracy and cyclic-message accuracy, in seed order from 0 to 7.

## Navigation baselines

Run the following from the worker directory with Habitat-Sim for the first two commands and PyTorch CUDA for the third.

```bash
sim/bin/python3 -u nav.py val
sim/bin/python3 -u nav.py train_2k
../hindsight/.venv/bin/python3 -u fit_nav.py
```

This is a custom navigation subtask. Each eligible layout supplies three category-unique target locations projected onto the static HSSD navmesh. The movable episode objects are not spawned. Goals are balanced across the three candidates. The agent must end within 0.75 m geodesic distance in at most 100 actions. Starting distances are 2–15 m. Random walking and all three greedy navigation options are executed in Habitat from the same pose. The high-level policy learns one option choice using cached terminal outcomes. It sees category IDs, candidate distances and a synthetic category message. The low-level follower uses privileged navigation maps for all directed options. No dialogue generation or manipulation is evaluated. No HER, standard HER and CHR share architecture and exploration settings. Unknown categories map to a shared zero embedding. The cyclic control substitutes a different message. This setup tests message use in option selection, not end-to-end PARTNR-Dialog success.
