"""Train the published K=8 CHR listener and probe its naturally shared words."""
import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trainer", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--shard", type=int, choices=range(4), default=0)
parser.add_argument("--timesteps", type=int, default=10_000_000)
parser.add_argument("--layouts", type=int, default=512)
parser.add_argument("--count", type=int, choices=range(1, 9), default=8)
parser.add_argument("--require-gpu", action="store_true")
args = parser.parse_args()
if args.require_gpu and jax.default_backend() != "gpu":
    raise RuntimeError(f"GPU required, visible devices: {jax.devices()}")
sys.path.insert(0, str(args.trainer.resolve()))
with patch.object(sys, "argv", ["her_slk.py", "--k", "8", "--listener", "attn",
                               "--reward", "sparse", "--ratio", "0.8", "--timesteps", str(args.timesteps)]):
    import her_slk as trainer
with patch.object(sys, "argv", ["prop2_geometry.py"]):
    import prop2_geometry as geometry
geometry.env = trainer.env
geometry.K = trainer.K
assert trainer.T == geometry.T == 25


def probe_layout(params, key, first, second, word):
    reset_key, travel_key, movement_key = jax.random.split(key, 3)
    _, initial = trainer.env.reset(reset_key)
    targets = jnp.array([first, second])
    positions = initial.p_pos[2 + targets]
    steps = jax.vmap(lambda goal: geometry.steps_to(initial, goal, travel_key))(targets)
    eligible = ((steps[0] != steps[1]) & (steps.max() <= trainer.T)
                & (jnp.linalg.norm(positions[0] - positions[1]) > 2 * trainer.a.radius))
    near = steps.argmin()
    far = 1 - near
    relative = positions - initial.p_pos[1]
    lengths = jnp.linalg.norm(relative, axis=1)
    directions = relative / jnp.maximum(lengths[:, None], 1e-8)
    heading_eligible = eligible & (lengths.min() > trainer.a.radius) & (directions[0] @ directions[1] < 0.5)

    def play(state):
        def step(carry, _):
            state, key = carry
            key, next_key = jax.random.split(key)
            observation = trainer.listener_obs(state.p_pos, state.p_vel[1], state.c[0])
            move = trainer.net.apply(params, observation)[:5].argmax()
            _, state, _, _, _ = trainer.env.step_env(next_key, state, {"speaker_0": word, "listener_0": move})
            return (state, key), state.p_pos[1]

        _, path = jax.lax.scan(step, (state, movement_key), None, trainer.T)
        hit = jnp.linalg.norm(path[-1] - positions, axis=1) < trainer.a.radius
        heading = (path[5] - initial.p_pos[1]) @ (directions[near] - directions[far])
        return jnp.stack([hit[near], hit[far]]), jnp.sign(heading)

    swapped = initial.replace(p_pos=initial.p_pos.at[2 + targets].set(positions[::-1]))
    hits, headings = jax.vmap(play)(jax.tree.map(lambda a, b: jnp.stack([a, b]), initial, swapped))
    return jnp.stack([eligible, eligible * hits[:, 0].sum(), eligible * hits[:, 1].sum(),
                      eligible & hits[:, 0].all(), eligible & hits[:, 1].all(),
                      heading_eligible, heading_eligible * headings.sum()]).astype(jnp.int32)


def write_atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def evaluate_seed(params, keys, measure):
    words = np.asarray(trainer.net.apply(params, jax.vmap(trainer.speaker_obs)(jnp.arange(8)))[:, :8]).argmax(1)
    multiplicities = np.bincount(words, minlength=8)
    singleton_words = np.flatnonzero(multiplicities == 1)
    pairs = []
    for word in np.flatnonzero(multiplicities == 2):
        first, second = np.flatnonzero(words == word)
        pair = dict(targets=[int(first), int(second)], word=int(word))
        conditions = {"shared": int(word)}
        if singleton_words.size:
            conditions["control"] = int(singleton_words[0])
        for label, message in conditions.items():
            totals = np.asarray(measure(params, keys, np.int32(first), np.int32(second), np.int32(message))).sum(axis=0)
            eligible, near, far, both_near, both_far, heading_eligible, heading_sum = map(int, totals)
            assert near + far <= 2 * eligible and both_near + both_far <= eligible
            pair[label] = dict(message=message, eligible=eligible, near=near, far=far, neither=2*eligible-near-far,
                               near_both=both_near, far_both=both_far, heading_eligible=heading_eligible,
                               heading_sign_sum=heading_sum)
        pairs.append(pair)
    return dict(words=words.tolist(), pairs=pairs)


if __name__ == "__main__":
    output = args.output / f"steps-{args.timesteps}-shard-{args.shard}-n{args.count}"
    output.mkdir(exist_ok=True, parents=True)
    start = 8 * args.shard
    indices = list(range(start, start + args.count))
    keys = jax.random.split(jax.random.PRNGKey(0), 32)[indices[0]:indices[-1]+1]
    checkpoint = output / "models.msgpack"
    print(f"backend={jax.default_backend()} devices={jax.devices()} seed_indices={indices}", flush=True)
    if checkpoint.exists():
        trained = serialization.msgpack_restore(checkpoint.read_bytes())
    else:
        def fit(key):
            _, _, _, final, params = trainer.make_train(trainer.CODE["canon"])(key)
            return dict(params=params, final=final)
        trained = jax.device_get(jax.jit(jax.vmap(fit))(keys))
        write_atomic(checkpoint, serialization.to_bytes(trained))
    layouts = jax.random.split(jax.random.PRNGKey(20261203), args.layouts)
    measure = jax.jit(jax.vmap(probe_layout, in_axes=(None, 0, None, None, None)))
    records = []
    for index, seed in enumerate(indices):
        params = jax.tree.map(lambda weights: weights[index], trained["params"])
        record = evaluate_seed(params, layouts, measure)
        final = trained["final"][index]
        assert len(set(record["words"])) == final[4]
        record.update(seed=seed, normal_success=float(final[1]), shuffled_success=float(final[3]))
        records.append(record)
    result = dict(trainer_commit="329819d", root_seed=0, layout_seed=20261203, layouts=args.layouts,
                  timesteps=args.timesteps, backend=jax.default_backend(), seeds=records)
    write_atomic(output / f"probe-{args.layouts}.json", (json.dumps(result, indent=2)+"\n").encode())
    print(f"completed {len(records)} seeds, {sum(len(r['pairs']) for r in records)} two-goal words", flush=True)
