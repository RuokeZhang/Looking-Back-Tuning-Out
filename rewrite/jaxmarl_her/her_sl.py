"""VDN-FF on JaxMARL MPE_simple_speaker_listener_v4 with hindsight relabeling.

Matches JaxMARL's baselines/QLearning/vdn_ff.py + config/alg/vdn_ff_mpe.yaml (shared Q network with
agent one-hot, RAdam lr .005 linearly decayed, grad clip 25, hard target update every 200 updates,
gamma .9, eps 1 -> .05 over 10% of updates, 1e5-transition buffer, batch 32, learning starts at
1e4 steps, test on 512 envs x 30 steps). The flat buffer is replaced by an episode buffer so that
goals can be relabeled; collection is episode-aligned (NUM_ENVS=20 x 25 steps = 500 steps per update,
vs 32 x 16 = 512 in the original).

Methods (vmapped together with seeds):
  none        no relabeling (should reproduce the official baseline)
  naive       relabel the goal landmark, keep the logged speaker message and speaker action
  consistent  relabel the goal landmark and regenerate the speaker's message/action under it
Reward: "dense" (the original -||listener - goal||^2) or "sparse" (1 if within RADIUS of the goal).
"""
import argparse, json, time
import jax, jax.numpy as jnp
import optax, flax.linen as nn
import jaxmarl

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--reward", default="dense", choices=["dense", "sparse"])
p.add_argument("--radius", type=float, default=0.1)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--layers", type=int, default=2, help="JaxMARL NUM_LAYERS (2 = linear Q, as in the official config)")
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--mixer", default="vdn", choices=["vdn", "iql"])
p.add_argument("--speaker", default="td", choices=["td", "bandit"],
               help="td: speaker learns from the joint TD target; bandit: one message per episode, learned by "
                    "grounded hindsight regression on what the goal-blind listener did (valid for any landmark)")
p.add_argument("--ps", type=float, default=0.0, help="positive-signalling bias weight (Eccles et al. 2019)")
p.add_argument("--ontarget", action="store_true", help="relabel only to a landmark the listener actually reached")
p.add_argument("--speaker_eps_frac", type=float, default=0.1, help="fraction of updates over which speaker eps decays")
p.add_argument("--out", default="results/sl.json")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

env = jaxmarl.make("MPE_simple_speaker_listener_v4")
T = env.max_steps                     # 25
NE, B, GAMMA, LR = 20, 32, 0.9, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)                # 4000 episodes = 1e5 transitions
LEARN_START = 10000
TARGET_EVERY = 200
OBS, ACT, NA = 11 + 2, 5, 2
METHODS = a.methods.split(",")
CODE = {"none": 0, "naive": 1, "consistent": 2, "split": 3, "canon": 4}


class QNetwork(nn.Module):  # identical to JaxMARL vdn_ff.QNetwork
    action_dim: int
    hidden_size: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.num_layers - 1):
            x = nn.relu(nn.Dense(self.hidden_size)(x))
        return nn.Dense(self.action_dim)(x)


net = QNetwork(ACT, a.hidden, a.layers)
VALID = jnp.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], jnp.float32)   # speaker 3, listener 5


def colour(goal):
    return jnp.full((3,), 0.15).at[goal].set(0.65)


def obs_from(pos, vel, comm, goal):
    """Padded + one-hot observations [2, 13] for one time step (JaxMARL CTRolloutManager layout)."""
    so = jnp.concatenate([colour(goal), jnp.zeros(8), jnp.array([1.0, 0.0])])
    lo = jnp.concatenate([vel, (pos[2:] - pos[1]).ravel(), comm, jnp.array([0.0, 1.0])])
    return jnp.stack([so, lo])


def reward(pos, goal):
    d2 = jnp.sum((pos[1] - pos[2 + goal]) ** 2)
    if a.reward == "dense":
        return -d2
    return (d2 < a.radius ** 2).astype(jnp.float32)


def greedy(q):
    return jnp.argmax(q - (1 - VALID) * 1e10, -1)


def make_train(method_code):
    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        sched = optax.linear_schedule(LR, 1e-10, NU)
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(sched))
        opt = tx.init(params)
        buf = dict(
            pos=jnp.zeros((BUF_EP, T + 1, 5, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2)),
            comm=jnp.zeros((BUF_EP, T + 1, 3)), act=jnp.zeros((BUF_EP, T, 2), jnp.int32),
            goal=jnp.zeros((BUF_EP,), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)
        seps_sched = optax.linear_schedule(1.0, 0.05, a.speaker_eps_frac * NU)

        def rollout(params, rng, eps, n_env, greedy_only=False, shuffle=False, seps=None):
            seps = eps if seps is None else seps
            rng, rr, rm1, rm2 = jax.random.split(rng, 4)
            obs0, st = jax.vmap(env.reset)(jax.random.split(rr, n_env))
            so = jax.vmap(lambda g: obs_from(jnp.zeros((5, 2)), jnp.zeros(2), jnp.zeros(3), g)[0])(st.goal)
            m0 = jnp.argmax(net.apply(params, so)[:, :3], -1)
            m0 = jnp.where((jax.random.uniform(rm1, (n_env,)) < seps) & (not greedy_only),
                           jax.random.randint(rm2, (n_env,), 0, 3), m0)

            def step(carry, _):
                st, rng = carry
                rng, ra, re, rs = jax.random.split(rng, 4)
                cm = st.c[:, 0]
                if shuffle:
                    cm = jnp.roll(cm, 1, 0)   # listener hears another episode's message
                o = jax.vmap(obs_from)(st.p_pos, st.p_vel[:, 1], cm, st.goal)
                q = net.apply(params, o)                                   # [E,2,5]
                g = greedy(q)
                rnd = jax.random.randint(ra, g.shape, 0, 5) % jnp.array([3, 5])
                e2 = jnp.array([seps, eps])
                act = jnp.where((jax.random.uniform(re, g.shape) < e2) & (not greedy_only), rnd, g)
                if a.speaker == "bandit":
                    act = act.at[:, 0].set(m0)
                actions = {"speaker_0": act[:, 0], "listener_0": act[:, 1]}
                _, st2, rew, done, _ = jax.vmap(env.step_env)(jax.random.split(rs, n_env), st, actions)
                rec = (st.p_pos, st.p_vel[:, 1], st.c[:, 0], act)
                return (st2, rng), (rec, st2.p_pos, st2.p_vel[:, 1], st2.c[:, 0])

            (stT, rng), (rec, pos_n, vel_n, c_n) = jax.lax.scan(step, (st, rng), None, T)
            pos = jnp.concatenate([rec[0], pos_n[-1:]], 0).swapaxes(0, 1)  # [E,T+1,5,2]
            vel = jnp.concatenate([rec[1], vel_n[-1:]], 0).swapaxes(0, 1)
            comm = jnp.concatenate([rec[2], c_n[-1:]], 0).swapaxes(0, 1)
            act = rec[3].swapaxes(0, 1)
            return dict(pos=pos, vel=vel, comm=comm, act=act, goal=st.goal), rng

        def evaluate(params, rng):
            so3 = jax.vmap(lambda g: obs_from(jnp.zeros((5, 2)), jnp.zeros(2), jnp.zeros(3), g)[0])(jnp.arange(3))
            ms = jnp.argmax(net.apply(params, so3)[:, :3], -1)
            distinct = 1.0 + (ms[1] != ms[0]) + ((ms[2] != ms[0]) & (ms[2] != ms[1]))
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True), distinct[None]])

        def evaluate1(params, rng, shuffle):
            ep, _ = rollout(params, rng, 0.0, 512, True, shuffle)
            r = jax.vmap(lambda P, g: jax.vmap(lambda x: reward(x, g))(P[1:]))(ep["pos"], ep["goal"])
            d = jnp.sqrt(jnp.sum((ep["pos"][:, -1, 1] - ep["pos"][jnp.arange(512), -1, 2 + ep["goal"]]) ** 2, -1))
            # JaxMARL logs per-agent episode return x num_agents; both agents share r
            return jnp.stack([2 * r.sum(1).mean(), (d < a.radius).mean()])

        def update(carry, it):
            params, tparams, opt, buf, rng = carry
            eps = eps_sched(it)
            seps = seps_sched(it)
            ep, rng = rollout(params, rng, eps, NE, seps=seps)
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b, e: b.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r3, r4 = jax.random.split(rng, 5)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            fut = t + 1 + (jax.random.uniform(r3, (B,)) * (T - t)).astype(jnp.int32).clip(max=T - 1 - t)
            pos, vel, comm = buf["pos"][ei], buf["vel"][ei], buf["comm"][ei]
            g0 = buf["goal"][ei]
            act = buf["act"][ei, t]
            # achieved goal = landmark nearest to the listener at the future step
            fp = pos[jnp.arange(B), fut]
            ach = jnp.argmin(jnp.sum((fp[:, 2:] - fp[:, 1:2]) ** 2, -1), -1)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & (method_code > 0)
            if a.ontarget:
                # first landmark the listener comes within RADIUS of after t
                dd = jnp.sum((pos[:, :, 2:] - pos[:, :, 1:2]) ** 2, -1)              # [B,T+1,3]
                near = (dd < a.radius ** 2) & (jnp.arange(T + 1)[None, :, None] > t[:, None, None])
                anyk = near.any(-1)
                has = anyk.any(-1)
                tf = jnp.argmax(anyk, -1)
                ach = jnp.argmax(near[jnp.arange(B), tf], -1)
                rel = rel & has
            goal = jnp.where(rel, ach, g0)
            # consistent: regenerate the speaker's message (= its greedy action) under the new goal
            so = jax.vmap(lambda g: obs_from(jnp.zeros((5, 2)), jnp.zeros(2), jnp.zeros(3), g)[0])(goal)
            m_new = greedy(net.apply(params, so)[:, None].repeat(2, 1))[:, 0]
            # regenerate with the speaker's behaviour policy (eps-greedy), matching how logged messages arose
            rng, r5, r6 = jax.random.split(rng, 3)
            replay_epsilon = 0.0 if method_code == CODE["canon"] else seps
            m_new = jnp.where(jax.random.uniform(r5, (B,)) < replay_epsilon, jax.random.randint(r6, (B,), 0, 3), m_new)
            regen = (method_code == CODE["canon"]) | (rel & ((method_code == 2) | (method_code == 3)))
            m_oh = jax.nn.one_hot(m_new, 3)
            c_t = jnp.where(regen[:, None], jnp.where(t[:, None] > 0, m_oh, 0.0), comm[jnp.arange(B), t])
            c_t1 = jnp.where(regen[:, None], m_oh, comm[jnp.arange(B), t + 1])
            a_s = jnp.where(regen, m_new, act[:, 0])
            act = act.at[:, 0].set(a_s)
            o0 = jax.vmap(obs_from)(pos[jnp.arange(B), t], vel[jnp.arange(B), t], c_t, goal)
            o1 = jax.vmap(obs_from)(pos[jnp.arange(B), t + 1], vel[jnp.arange(B), t + 1], c_t1, goal)
            r = jax.vmap(reward)(pos[jnp.arange(B), t + 1], goal) * NA       # VDN global = sum over agents
            done = (t + 1 == T).astype(jnp.float32)
            qn = net.apply(tparams, o1) - (1 - VALID) * 1e10
            y = r + (1 - done) * GAMMA * qn.max(-1).sum(-1)
            # IQL: per-agent targets with the shared team reward (r / NA undoes the VDN sum)
            yi = (r / NA)[:, None] + (1 - done)[:, None] * GAMMA * qn.max(-1)

            # naive-relabeled twin of the same samples (logged message and speaker action)
            act_nv = buf["act"][ei, t]
            o0n = jax.vmap(obs_from)(pos[jnp.arange(B), t], vel[jnp.arange(B), t], comm[jnp.arange(B), t], goal)
            o1n = jax.vmap(obs_from)(pos[jnp.arange(B), t + 1], vel[jnp.arange(B), t + 1], comm[jnp.arange(B), t + 1], goal)
            qnn = net.apply(tparams, o1n) - (1 - VALID) * 1e10
            yn = r + (1 - done) * GAMMA * qnn.max(-1).sum(-1)
            yin = (r / NA)[:, None] + (1 - done)[:, None] * GAMMA * qnn.max(-1)
            is_split = method_code == 3

            # grounded speaker hindsight: any landmark k, logged per-episode message m0, outcome of the goal-blind listener
            rng, r7 = jax.random.split(rng)
            kk = jax.random.randint(r7, (B,), 0, 3)
            m0 = buf["act"][ei, 0, 0]
            dk = jnp.sum((pos[:, 1:, 1] - pos[jnp.arange(B), 1:, 2 + kk]) ** 2, -1)   # [B,T]
            if a.reward == "sparse":
                ys = (dk < a.radius ** 2).any(-1).astype(jnp.float32)
            else:
                ys = -dk.mean(-1)
            sok = jax.vmap(lambda g: obs_from(jnp.zeros((5, 2)), jnp.zeros(2), jnp.zeros(3), g)[0])(kk)

            def loss_fn(pp):
                q = net.apply(pp, o0)
                qa = jnp.take_along_axis(q, act[..., None], -1)[..., 0]          # [B,2]
                joint = jnp.mean((qa.sum(-1) - y) ** 2)
                # split: listener term from consistent samples, speaker term from naive samples
                l_cons = jnp.mean((jax.lax.stop_gradient(qa[:, 0]) + qa[:, 1] - y) ** 2)
                qn_ = net.apply(pp, o0n)
                qan = jnp.take_along_axis(qn_, act_nv[..., None], -1)[..., 0]
                s_nv = jnp.mean((qan[:, 0] + jax.lax.stop_gradient(qan[:, 1]) - yn) ** 2)
                if a.speaker == "bandit":
                    qs = jnp.take_along_axis(net.apply(pp, sok)[:, :3], m0[:, None], -1)[:, 0]
                    # positive signalling: maximise H(m) - H(m|g) of the speaker's softmax policy over the 3 goals
                    so3 = jax.vmap(lambda g: obs_from(jnp.zeros((5, 2)), jnp.zeros(2), jnp.zeros(3), g)[0])(jnp.arange(3))
                    pi = jax.nn.softmax(net.apply(pp, so3)[:, :3] / 0.1, -1)
                    H = lambda q: -jnp.sum(q * jnp.log(q + 1e-8), -1)
                    ps_loss = -(H(pi.mean(0)) - H(pi).mean())
                    return jnp.mean((qa[:, 1] - yi[:, 1]) ** 2) + jnp.mean((qs - ys) ** 2) + a.ps * ps_loss
                if a.mixer == "vdn":
                    return jnp.where(is_split, l_cons + s_nv, joint)
                iql = jnp.mean(jnp.sum((qa - yi) ** 2, -1))
                iql_split = jnp.mean((qa[:, 1] - yi[:, 1]) ** 2) + jnp.mean((qan[:, 0] - yin[:, 0]) ** 2)
                return jnp.where(is_split, iql_split, iql)

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params2 = optax.apply_updates(params, upd)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), params2, params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            rng, re = jax.random.split(rng)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(params, re), lambda: jnp.zeros(5))
            return (params, tparams, opt, buf, rng), ev

        (params, *_), evs = jax.lax.scan(update, (params, params, opt, buf, rng), jnp.arange(NU))
        rng, re = jax.random.split(rng)
        return evs[:: NU // 20], evaluate(params, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in METHODS:
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), final=final.tolist(),
                                 cols=["return", "success", "return_shuffled_msg", "success_shuffled_msg"])
        fr, fs, frs, fss = final[:, 0], final[:, 1], final[:, 2], final[:, 3]
        se = lambda x: x.std() / a.seeds ** .5
        print(f"{m:11s} return {fr.mean():7.2f} ± {se(fr):.2f} | success {fs.mean():.3f} ± {se(fs):.3f} | "
              f"msg-use: return gap {(fr - frs).mean():6.2f} ± {se(fr - frs):.2f}, success gap {(fs - fss).mean():.3f} | "
              f"distinct msgs {final[:, 4].mean():.2f} | AUC-return {curve[..., 0].mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
