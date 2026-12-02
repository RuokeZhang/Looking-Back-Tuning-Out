"""Reference scores on MPE speaker-listener: oracle listener (knows goal), message-blind listener
(heads to landmark centroid), and a static listener. Same return convention as JaxMARL (2 x sum r)."""
import jax, jax.numpy as jnp, jaxmarl
env = jaxmarl.make("MPE_simple_speaker_listener_v4")
def run(policy, n=4096, seed=0):
    obs, st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), n))
    def step(st, k):
        d = (st.p_pos[jnp.arange(n), 2 + st.goal] if policy == "oracle" else st.p_pos[:, 2:].mean(1)) - st.p_pos[:, 1]
        d = d - 0.35 * st.p_vel[:, 1]          # light damping so it settles near the target
        ax = jnp.argmax(jnp.abs(d), -1)
        sgn = jnp.sign(jnp.take_along_axis(d, ax[:, None], 1)[:, 0])
        # listener actions: 1:-x 2:+x 3:-y 4:+y
        la = jnp.where(ax == 0, jnp.where(sgn > 0, 2, 1), jnp.where(sgn > 0, 4, 3))
        la = jnp.where(policy == "static", 0, la)
        acts = {"speaker_0": jnp.zeros(n, jnp.int32), "listener_0": la}
        _, st2, r, _, _ = jax.vmap(env.step_env)(jax.random.split(k, n), st, acts)
        return st2, r["listener_0"]
    st, rs = jax.lax.scan(step, st, jax.random.split(jax.random.PRNGKey(seed + 1), env.max_steps))
    d = jnp.linalg.norm(st.p_pos[:, 1] - st.p_pos[jnp.arange(n), 2 + st.goal], axis=-1)
    return float(2 * rs.sum(0).mean()), float((d < 0.1).mean())
for pol in ("oracle", "blind", "static"):
    print(pol, "return %.2f success %.3f" % run(pol))
