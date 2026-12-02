"""Keyed rendezvous: a task whose reward requires a joint physical act plus communication.

MPE-style point masses (damping .25, dt .1, accel 5, 25 steps) in [-1,1]^2 with 3 landmarks and 3 plates.
Helper H sees the goal k and sends one message per episode. Walker W sees landmarks, plates, H's position
and the message, but not k. Team reward 1 at every step where H is on plate k AND W is on landmark k
(radius RAD). Neither agent can earn reward alone.

Learners: shared Q network with agent one-hot (5 moves for both; 3 message outputs for H), VDN over the two
movement Qs with the team reward, grounded-hindsight message learning (+ positive signalling) for H.

Relabeling (prob ratio), applied to the TEAM goal:
  none        original goals only
  naive       relabel k -> k' and keep the logged message
  consistent  relabel k -> k' and regenerate the message under k'
Hindsight goal source:
  joint       k' such that the joint act for k' happened after t   (the "expressible + physically consistent" set)
  walker      k' = landmark the walker reached after t (per-agent HER; ignores what the helper physically did)
Measured: success (joint act for the true goal at any step), joint-act frequency for ANY key during training,
message use (true vs shuffled message).
"""
import argparse, json, time
import jax, jax.numpy as jnp
import optax, flax.linen as nn

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=8)
p.add_argument("--timesteps", type=float, default=1e7)
p.add_argument("--ratio", type=float, default=0.8)
p.add_argument("--rad", type=float, default=0.15)
p.add_argument("--source", default="joint", choices=["joint", "walker"])
p.add_argument("--reward", default="sparse", choices=["sparse", "dense"],
               help="dense: -(d(H,plate_k)+d(W,landmark_k))/2 + 1[joint act k] (MPE-style shaping + bonus)")
p.add_argument("--ps", type=float, default=0.1)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--hidden", type=int, default=64)
p.add_argument("--methods", default="none,naive,consistent")
p.add_argument("--out", default="results/collab.json")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

T, K, V = 25, 3, 3
NE, B, GAMMA, LR = 20, 32, 0.9, 0.005
NU = int(a.timesteps // (NE * T))
BUF_EP = int(1e5 // T)
LEARN_START, TARGET_EVERY = 10000, 200
DAMP, DT, ACC = 0.25, 0.1, 5.0
OBS, NOUT = 21 + 2, 5 + V
CODE = {"none": 0, "naive": 1, "consistent": 2}
MOVES = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], jnp.float32)
IDS = jnp.eye(2)


class QNetwork(nn.Module):
    action_dim: int
    hidden_size: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(1, self.num_layers - 1):
            x = nn.relu(nn.Dense(self.hidden_size)(x))
        return nn.Dense(self.action_dim)(x)


net = QNetwork(NOUT, a.hidden, a.layers)


def reset(rng):
    r1, r2, r3 = jax.random.split(rng, 3)
    agents = jax.random.uniform(r1, (2, 2), minval=-1, maxval=1)
    lm = jax.random.uniform(r2, (2 * K, 2), minval=-1, maxval=1)      # [0:K] landmarks, [K:2K] plates
    goal = jax.random.randint(r3, (), 0, K)
    return agents, jnp.zeros((2, 2)), lm, goal


def step(pos, vel, mv):
    vel = vel * (1 - DAMP) + MOVES[mv] * ACC * DT
    return jnp.clip(pos + vel * DT, -1.5, 1.5), vel


def obs_from(pos, vel, lm, msg_oh, goal):
    """[2, 23]. Helper sees the goal; walker sees the message (msg_oh = 0 before the first step)."""
    h = jnp.concatenate([jax.nn.one_hot(goal, K), pos[0], vel[0], (lm[K:] - pos[0]).ravel(),
                         (lm[:K] - pos[0]).ravel(), pos[1] - pos[0], IDS[0]])
    w = jnp.concatenate([vel[1], (lm[:K] - pos[1]).ravel(), (lm[K:] - pos[1]).ravel(), pos[0] - pos[1], msg_oh,
                         jnp.zeros(2), IDS[1]])
    return jnp.stack([h, w])


def joint_acts(pos, lm):
    """[K] bool: helper on plate k and walker on landmark k."""
    on_plate = jnp.linalg.norm(lm[K:] - pos[0], axis=-1) < a.rad
    on_lm = jnp.linalg.norm(lm[:K] - pos[1], axis=-1) < a.rad
    return on_plate & on_lm, on_lm


def speaker_obs(goal):
    return jnp.concatenate([jax.nn.one_hot(goal, K), jnp.zeros(18), IDS[0]])


def make_train(code):
    def train(rng):
        rng, r0 = jax.random.split(rng)
        params = net.init(r0, jnp.zeros((1, OBS)))
        tx = optax.chain(optax.clip_by_global_norm(25.0), optax.radam(optax.linear_schedule(LR, 1e-10, NU)))
        opt = tx.init(params)
        buf = dict(pos=jnp.zeros((BUF_EP, T + 1, 2, 2)), vel=jnp.zeros((BUF_EP, T + 1, 2, 2)),
                   lm=jnp.zeros((BUF_EP, 2 * K, 2)), mv=jnp.zeros((BUF_EP, T, 2), jnp.int32),
                   msg=jnp.zeros((BUF_EP,), jnp.int32), goal=jnp.zeros((BUF_EP,), jnp.int32))
        eps_sched = optax.linear_schedule(1.0, 0.05, 0.1 * NU)

        def speak(params, goal, rng, eps):
            m = jnp.argmax(net.apply(params, jax.vmap(speaker_obs)(goal))[:, 5:], -1)
            r1, r2 = jax.random.split(rng)
            return jnp.where(jax.random.uniform(r1, m.shape) < eps, jax.random.randint(r2, m.shape, 0, V), m)

        def rollout(params, rng, eps, n, shuffle=False):
            rng, rr, rs = jax.random.split(rng, 3)
            pos, vel, lm, goal = jax.vmap(reset)(jax.random.split(rr, n))
            msg = speak(params, goal, rs, eps)
            heard = jnp.roll(msg, 1) if shuffle else msg

            def body(carry, t):
                pos, vel, rng = carry
                rng, ra, re = jax.random.split(rng, 3)
                moh = jnp.where(t > 0, jax.nn.one_hot(heard, V), 0.0)
                o = jax.vmap(obs_from)(pos, vel, lm, moh, goal)
                mv = jnp.argmax(net.apply(params, o)[..., :5], -1)
                mv = jnp.where(jax.random.uniform(re, mv.shape) < eps, jax.random.randint(ra, mv.shape, 0, 5), mv)
                pos2, vel2 = jax.vmap(jax.vmap(step))(pos, vel, mv)
                return (pos2, vel2, rng), (pos, vel, mv)

            (posT, velT, rng), (P, Vv, M) = jax.lax.scan(body, (pos, vel, rng), jnp.arange(T))
            cat = lambda x, y: jnp.concatenate([x, y[None]], 0).swapaxes(0, 1)
            return dict(pos=cat(P, posT), vel=cat(Vv, velT), lm=lm, mv=M.swapaxes(0, 1), msg=msg, goal=goal), rng

        def evaluate1(params, rng, shuffle):
            ep, _ = rollout(params, rng, 0.0, 512, shuffle)
            ja, _ = jax.vmap(jax.vmap(joint_acts, in_axes=(0, None)))(ep["pos"][:, 1:], ep["lm"])   # [n,T,K]
            hit = jnp.take_along_axis(ja, ep["goal"][:, None, None], -1)[..., 0]
            return jnp.stack([hit.any(-1).mean(), hit.sum(-1).mean()])

        def evaluate(params, rng):
            return jnp.concatenate([evaluate1(params, rng, False), evaluate1(params, rng, True)])

        def update(carry, it):
            params, tparams, opt, buf, rng, jstat = carry
            eps = eps_sched(it)
            ep, rng = rollout(params, rng, eps, NE)
            # training-time joint-act frequency for ANY key, and for the commanded key
            ja_tr, _ = jax.vmap(jax.vmap(joint_acts, in_axes=(0, None)))(ep["pos"][:, 1:], ep["lm"])
            jstat = jnp.stack([ja_tr.any(-1).any(-1).mean(),
                               jnp.take_along_axis(ja_tr, ep["goal"][:, None, None], -1)[..., 0].any(-1).mean()])
            idx = (it * NE + jnp.arange(NE)) % BUF_EP
            buf = jax.tree.map(lambda b_, e: b_.at[idx].set(e), buf, ep)
            filled = jnp.minimum((it + 1) * NE, BUF_EP)
            rng, r1, r2, r4, r5, r6, r7 = jax.random.split(rng, 7)
            ei = jax.random.randint(r1, (B,), 0, filled)
            t = jax.random.randint(r2, (B,), 0, T)
            ar = jnp.arange(B)
            pos, vel, lm = buf["pos"][ei], buf["vel"][ei], buf["lm"][ei]
            g0, msg0, mv = buf["goal"][ei], buf["msg"][ei], buf["mv"][ei, t]
            ja, onl = jax.vmap(jax.vmap(joint_acts, in_axes=(0, None)))(pos, lm)               # [B,T+1,K]
            later = jnp.arange(T + 1)[None, :, None] > t[:, None, None]
            if a.reward == "sparse":
                src = (ja if a.source == "joint" else onl) & later
                anyk = src.any(-1)
                tf = jnp.argmax(anyk, 1)
                ach = jnp.argmax(src[ar, tf], -1)
                avail = anyk.any(1)
            else:
                # dense: achieved key at a random future step = best combined fit (joint) or walker's nearest landmark
                rng, r8 = jax.random.split(rng)
                fut = t + 1 + (jax.random.uniform(r8, (B,)) * (T - t)).astype(jnp.int32).clip(max=T - 1 - t)
                fp = pos[ar, fut]
                dW = jnp.linalg.norm(lm[:, :K] - fp[:, 1:2], axis=-1)
                dH = jnp.linalg.norm(lm[:, K:] - fp[:, 0:1], axis=-1)
                ach = jnp.argmin(dW + dH if a.source == "joint" else dW, -1)
                avail = jnp.ones(B, bool)
            rel = (jax.random.uniform(r4, (B,)) < a.ratio) & avail & (code > 0)
            goal = jnp.where(rel, ach, g0)
            m_new = speak(params, goal, r5, eps)
            msg = jnp.where(rel & (code == 2), m_new, msg0)
            moh = jax.nn.one_hot(msg, V)
            o0 = jax.vmap(obs_from)(pos[ar, t], vel[ar, t], lm, jnp.where(t[:, None] > 0, moh, 0.0), goal)
            o1 = jax.vmap(obs_from)(pos[ar, t + 1], vel[ar, t + 1], lm, moh, goal)
            r = jnp.take_along_axis(ja[ar, t + 1], goal[:, None], -1)[:, 0].astype(jnp.float32)
            if a.reward == "dense":
                p1 = pos[ar, t + 1]
                dWg = jnp.linalg.norm(lm[ar, goal] - p1[:, 1], axis=-1)
                dHg = jnp.linalg.norm(lm[ar, K + goal] - p1[:, 0], axis=-1)
                r = r - (dWg + dHg) / 2
            done = (t + 1 == T).astype(jnp.float32)
            yv = r + (1 - done) * GAMMA * net.apply(tparams, o1)[..., :5].max(-1).sum(-1)
            # grounded message learning: any key kk, logged message, did the goal-blind walker reach landmark kk?
            kk = jax.random.randint(r6, (B,), 0, K)
            ys = jnp.take_along_axis(onl[:, 1:], kk[:, None, None], -1)[..., 0].any(-1).astype(jnp.float32)
            sok = jax.vmap(speaker_obs)(kk)

            def loss_fn(pp):
                qa = jnp.take_along_axis(net.apply(pp, o0)[..., :5], mv[..., None], -1)[..., 0]
                qs = jnp.take_along_axis(net.apply(pp, sok)[:, 5:], msg0[:, None], -1)[:, 0]
                pi = jax.nn.softmax(net.apply(pp, jax.vmap(speaker_obs)(jnp.arange(K)))[:, 5:] / 0.1, -1)
                H = lambda x: -jnp.sum(x * jnp.log(x + 1e-8), -1)
                ps = -(H(pi.mean(0)) - H(pi).mean())
                return jnp.mean((qa.sum(-1) - yv) ** 2) + jnp.mean((qs - ys) ** 2) + a.ps * ps

            learn = (it + 1) * NE * T > LEARN_START
            g = jax.grad(loss_fn)(params)
            upd, opt2 = tx.update(g, opt, params)
            params = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), optax.apply_updates(params, upd), params)
            opt = jax.tree.map(lambda x, y_: jnp.where(learn, x, y_), opt2, opt)
            tparams = jax.tree.map(lambda x, y_: jnp.where(it % TARGET_EVERY == 0, x, y_), params, tparams)
            ev = jax.lax.cond(it % (NU // 20) == 0, lambda: evaluate(params, r7), lambda: jnp.zeros(4))
            return (params, tparams, opt, buf, rng, jstat), (ev, jstat)

        (params, *_), (evs, js) = jax.lax.scan(update, (params, params, opt, buf, rng, jnp.zeros(2)), jnp.arange(NU))
        rng, re = jax.random.split(rng)
        jcurve = js.reshape(20, -1, 2).mean(1)
        return evs[:: NU // 20], jcurve, evaluate(params, re)

    return train


if __name__ == "__main__":
    t0 = time.time()
    res = {"args": vars(a), "methods": {}}
    for m in a.methods.split(","):
        rngs = jax.random.split(jax.random.PRNGKey(a.seed), a.seeds)
        curve, jcurve, final = jax.block_until_ready(jax.jit(jax.vmap(make_train(CODE[m])))(rngs))
        res["methods"][m] = dict(curve=curve.tolist(), joint_act_train=jcurve.tolist(), final=final.tolist(),
                                 cols=["success", "steps_in_joint_act", "success_shuffled", "steps_shuffled"])
        se = lambda x: x.std() / a.seeds ** .5
        fs, fss = final[:, 0], final[:, 2]
        print(f"{m:11s} success {fs.mean():.3f} ± {se(fs):.3f} | joint-act steps {final[:, 1].mean():.2f} | "
              f"msg-use success gap {(fs - fss).mean():.3f} ± {se(fs - fss):.3f} | train joint-act (any key) "
              f"{jcurve[:, :, 0].mean():.3f}, (true key) {jcurve[:, :, 1].mean():.3f} | AUC {curve[..., 0].mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"))
