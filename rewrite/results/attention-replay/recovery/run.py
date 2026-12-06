"""Run paired recovery phases using the patched upstream trainer on a single GPU."""
import json
import os
import time
from pathlib import Path

import flax.serialization as serialization
import jax
import jax.numpy as jnp
import numpy as np

import her_slk as trainer


def write_bytes(path, value):
    temporary = path.with_suffix('.part')
    temporary.write_bytes(value)
    temporary.replace(path)


def write_arrays(path, values):
    temporary = path.with_suffix('.part')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **values)
    temporary.replace(path)


def main():
    args = trainer.a
    assert jax.default_backend() == 'gpu', jax.devices()
    assert args.k == 3 and args.listener == 'mlp' and args.moa == 0
    assert args.seeds % args.phase_size == 0
    updates = trainer.NU
    batch_steps = trainer.NE * trainer.T
    prefix_updates = args.prefix_steps // batch_steps
    assert prefix_updates * batch_steps == args.prefix_steps and updates * batch_steps == args.timesteps
    assert prefix_updates >= 20 and updates >= 20
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    settings = dict(args=vars(args), source='0daa3ab1e1e138050ba203e14d8fa8969cb434dc', gpu=jax.devices()[0].device_kind,
                    jax=jax.__version__, final_cols=['return','success','return_shuffled','success_shuffled','distinct_msgs','cf_follow','cf_stay','swap_follow','swap_stay'],
                    mi_cols=['I(G;M)','I(K;M)','I(Z;M)'])
    settings_file = destination / 'settings.json'
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError('Use a new output directory for a different protocol.')
    write_bytes(settings_file, json.dumps(settings, indent=2).encode())
    prefix = jax.jit(jax.vmap(trainer.make_phase(trainer.CODE['naive'], prefix_updates), in_axes=(0, 0, None)))
    fresh = jax.jit(jax.vmap(trainer.make_phase(trainer.CODE['canon'], updates), in_axes=(0, 0, None)))
    switched = jax.jit(jax.vmap(trainer.make_phase(trainer.CODE['canon'], updates, prefix_updates), in_axes=(0, 0, None, 0)))
    arms = {'prefix': (False, False), 'keep': (False, False), 'listener': (False, True),
            'speaker': (True, False), 'both': (True, True), 'fresh': (True, True)}
    print(f'{jax.devices()} | {args.seeds} seeds | {args.prefix_steps} + {int(args.timesteps)} steps', flush=True)
    for first in range(args.seed, args.seed + args.seeds, args.phase_size):
        ids = jnp.arange(first, first + args.phase_size, dtype=jnp.uint32)
        keys = jax.vmap(jax.random.PRNGKey)(ids)
        streams = lambda tag: jax.vmap(lambda key: jax.random.fold_in(key, tag))(keys)
        chunk = destination / str(first)
        chunk.mkdir(exist_ok=True)
        checkpoint_file = chunk / 'prefix.msgpack'
        checkpoint = None
        for arm, roles in arms.items():
            result_file = chunk / f'{arm}.npz'
            if result_file.exists():
                continue
            start = time.monotonic()
            print(f'{first} {arm} started', flush=True)
            if arm == 'prefix':
                trained, result = prefix(streams(0), streams(2), jnp.array(roles))
            elif arm == 'fresh':
                trained, result = fresh(streams(1), streams(2), jnp.array(roles))
            else:
                if checkpoint is None:
                    checkpoint = serialization.msgpack_restore(checkpoint_file.read_bytes())
                trained, result = switched(streams(1), streams(2), jnp.array(roles), checkpoint)
            result = jax.device_get(result)
            for name, values in result.items():
                if not np.isfinite(values).all():
                    raise FloatingPointError(f'{first}/{arm}/{name}')
            if arm == 'prefix':
                checkpoint = trained
                write_bytes(checkpoint_file, serialization.msgpack_serialize(jax.device_get(trained)))
            else:
                write_bytes(chunk / f'{arm}.msgpack', serialization.msgpack_serialize(jax.device_get(trained['params'])))
            del trained
            if arm != 'prefix':
                with np.load(chunk / 'prefix.npz') as baseline:
                    for field in ('initial', 'goal', 'alternate'):
                        np.testing.assert_array_equal(result[field], baseline[field])
            assert (result['alternate'] != result['goal']).all()
            elapsed = time.monotonic() - start
            write_arrays(result_file, dict(**result, seed=np.asarray(ids), seconds=elapsed))
            print(f'{first} {arm} completed | success {result["final"][:, 1].mean():.4f} | {elapsed:.1f}s', flush=True)
    write_bytes(destination / 'DONE', b'complete\n')


if __name__ == '__main__':
    main()
