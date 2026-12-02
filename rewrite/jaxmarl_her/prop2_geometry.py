"""Parameter-free test of the lock-in proposition (option model).

In the option model a listener that hears word m_j from observation o commits to a landmark; committing to landmark l
is worth c * gamma^{d_l(o)} under goal l and 0 under any other goal, where d_l(o) is the number of steps needed to reach l.
Ignoring m_j (committing to the nearest landmark n) is self-confirming iff
    d_j(o) - d_n(o) >= s*(q, rho, rule) = log(w_j / w_n) / log(1 / gamma).
We measure d_l(o) in JaxMARL's speaker-listener physics with a scripted greedy navigator from the episode's initial
state, and predict for every (q, rho, rule) cell the fraction of (state, word) pairs in which listening is NOT
self-confirming. Nothing is fitted to the outcomes. Usage: python prop2_geometry.py [n_states]
"""
import json, os, sys
import numpy as np
import jax, jax.numpy as jnp
from jaxmarl.environments.mpe.simple_speaker_listener import SimpleSpeakerListenerMPE

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
GAMMA, K, RADIUS = 0.9, 3, 0.1
env = SimpleSpeakerListenerMPE(action_type="Discrete")
T = env.max_steps


def steps_to(st, k, rng):
    """Steps for a greedy axis-aligned navigator to get within RADIUS of landmark k (T + 1 if never)."""
    def step(carry, _):
        st, rng, hit = carry
        rng, rs = jax.random.split(rng)
        d = st.p_pos[2 + k] - st.p_pos[1]
        v = st.p_vel[1]
        e = d - 0.3 * v                       # aim with a little damping so the navigator stops near the landmark
        ax = jnp.argmax(jnp.abs(e))
        act = jnp.where(ax == 0, jnp.where(e[0] < 0, 1, 2), jnp.where(e[1] < 0, 3, 4))
        _, st2, _, _, _ = env.step_env(rs, st, {"speaker_0": jnp.int32(0), "listener_0": act})
        near = jnp.linalg.norm(st2.p_pos[1] - st2.p_pos[2 + k]) < RADIUS
        return (st2, rng, hit | near), (hit | near)

    _, reached = jax.lax.scan(step, (st, rng, False), None, T)
    return jnp.where(reached.any(), jnp.argmax(reached) + 1, T + 1)


@jax.jit
def distances(rng):
    r1, r2 = jax.random.split(rng)
    _, st = env.reset(r1)
    return jax.vmap(lambda k: steps_to(st, k, r2))(jnp.arange(K))


def weights(q, r, rule):
    wj = (1 - r) * (q + (1 - q) / K) / K
    wn = (r / K if rule == "naive" else r * (1 - q) / K) + (1 - r) * (1 - q) / K ** 2
    return wj, wn


if __name__ == "__main__":
    D = np.array(jax.vmap(distances)(jax.random.split(jax.random.PRNGKey(0), N)))     # N x K steps
    n = D.argmin(1)
    gaps = np.concatenate([D[i, [j for j in range(K) if j != n[i]]] - D[i, n[i]] for i in range(N)])  # d_j - d_n
    print(f"distance advantage d_j - d_n (steps): mean {gaps.mean():.2f}, quartiles {np.percentile(gaps, [25, 50, 75])}")
    out = {"gaps": gaps.tolist(), "cells": []}
    for q in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for r in [0.2, 0.4, 0.6, 0.8]:
            for rule in ["naive", "consistent"]:
                wj, wn = weights(q, r, rule)
                s = np.log(wj / wn) / np.log(1 / GAMMA) if wn > 0 else np.inf
                free = float((gaps < s).mean())        # fraction of (state, word) pairs where listening can win
                f = f"results/trap/phase_q{q}_r{r}.json"
                mu = None
                if os.path.exists(f):
                    F = np.array(json.load(open(f))["methods"][rule]["final"]); mu = float((F[:, 1] - F[:, 3]).mean())
                out["cells"].append(dict(q=q, rho=r, rule=rule, s_star=float(s), not_locked=free, msg_use=mu))
                print(f"q={q:4} rho={r} {rule:10s} s*={s:6.2f} steps  not-locked fraction {free:.3f}  msg use {mu}")
    json.dump(out, open("results/prop2_geometry.json", "w"))
