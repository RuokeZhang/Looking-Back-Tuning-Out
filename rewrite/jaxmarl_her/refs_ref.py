"""Reference scores for MPE simple_reference: oracle (each agent goes to its own goal), blind (centroid), static."""
import jax, jax.numpy as jnp, jaxmarl
env = jaxmarl.make("MPE_simple_reference_v3")
def run(policy, n=4096, seed=0):
    _, st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), n))
    def step(st, k):
        tgt = st.p_pos[jnp.arange(n)[:, None], 2 + st.goal] if policy == "oracle" else st.p_pos[:, 2:].mean(1, keepdims=True).repeat(2, 1)
        d = tgt - st.p_pos[:, :2] - 0.35 * st.p_vel[:, :2]
        ax = jnp.argmax(jnp.abs(d), -1); sgn = jnp.sign(jnp.take_along_axis(d, ax[..., None], -1)[..., 0])
        mv = jnp.where(ax == 0, jnp.where(sgn > 0, 2, 1), jnp.where(sgn > 0, 4, 3))
        mv = jnp.where(policy == "static", 0, mv)
        _, st2, r, _, _ = jax.vmap(env.step_env)(jax.random.split(k, n), st, {"agent_0": mv[:, 0], "agent_1": mv[:, 1]})
        dd = jnp.linalg.norm(st2.p_pos[:, :2] - st2.p_pos[jnp.arange(n)[:, None], 2 + st2.goal], axis=-1)
        return st2, -dd.mean(-1)
    st, rs = jax.lax.scan(step, st, jax.random.split(jax.random.PRNGKey(seed + 1), env.max_steps))
    dT = jnp.linalg.norm(st.p_pos[:, :2] - st.p_pos[jnp.arange(n)[:, None], 2 + st.goal], axis=-1)
    return float(2 * rs.sum(0).mean()), float((dT < 0.1).all(-1).mean())
for pol in ("oracle", "blind", "static"):
    print(pol, "return %.2f success %.3f" % run(pol))
