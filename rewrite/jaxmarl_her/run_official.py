"""Run JaxMARL's official Q-learning baselines unchanged and save test-return curves.

Usage: python run_official.py <JaxMARL repo> <alg script e.g. vdn_ff> <alg config e.g. vdn_ff_mpe> <ENV_NAME> <seeds> <out.json> [KEY=VALUE ...]
"""
import sys, json, copy, importlib.util, time
import yaml, jax, jax.numpy as jnp

repo, script, cfg_name, env_name, seeds, out = sys.argv[1:7]
overrides = dict(kv.split("=", 1) for kv in sys.argv[7:])
spec = importlib.util.spec_from_file_location("alg", f"{repo}/{script}.py")
alg = importlib.util.module_from_spec(spec); spec.loader.exec_module(alg)
base = yaml.safe_load(open(f"{repo}/config/config.yaml"))
acfg = yaml.safe_load(open(f"{repo}/config/alg/{cfg_name}.yaml"))
config = {**base, **acfg, "ENV_NAME": env_name, "WANDB_MODE": "disabled", "SAVE_PATH": None}
for k, v in overrides.items():
    config[k] = yaml.safe_load(v)
def num(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v
config = {k: num(v) for k, v in config.items()}
env, _ = alg.env_from_config(copy.deepcopy(config))
rngs = jax.random.split(jax.random.PRNGKey(config["SEED"]), int(seeds))
t0 = time.time()
outs = jax.block_until_ready(jax.jit(jax.vmap(alg.make_train(config, env)))(rngs))
m = outs["metrics"]
every = int(config["NUM_UPDATES"] * config["TEST_INTERVAL"])
ret = m["test_returned_episode_returns"]  # [seeds, updates, (agents)]
ret = ret.mean(-1) if ret.ndim == 3 else ret
steps = m["env_step"][0]
idx = jnp.arange(0, ret.shape[1], every)
res = dict(config={k: v for k, v in config.items() if not isinstance(v, dict)}, env_step=steps[idx].tolist(),
           test_return=ret[:, idx].tolist(), seconds=time.time() - t0)
json.dump(res, open(out, "w"))
final = ret[:, -1]
print(f"{script} {env_name}: final test return {final.mean():.2f} ± {final.std() / len(final) ** .5:.2f} "
      f"(n={len(final)}, {res['seconds']:.0f}s)")
