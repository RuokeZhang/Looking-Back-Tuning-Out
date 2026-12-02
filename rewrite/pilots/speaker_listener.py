"""Pilot: hindsight relabeling when a teammate's behaviour depends on the goal.

Speaker sees the target cell g and sends one token m from a vocabulary of V. Listener sees its
own position and m (never g) and must walk to g. Team reward 1 when the listener stands on g.

Speaker: contextual-bandit Q_s(g, m). Its hindsight relabel (target := a cell the listener
reached after hearing m) is valid for every method, because the listener never sees g.
Listener: double DQN over (pos, m). Relabeling rules (future strategy, ratio .8):
  none        original goals only
  naive       relabel g -> z but keep the logged token m(g)
  consistent  relabel g -> z and regenerate the token with the speaker's current policy m(z)
  shuffled    control: relabel g -> z and use a random token (destroys message information)
"""
import argparse, json, math, time
import torch

DIRS = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]])


def mlp(S, din, h, dout, gen):
    ps = []
    for i, o in ((din, h), (h, h), (h, dout)):
        w = torch.randn(S, i, o, device=gen.device, generator=gen) * math.sqrt(2 / i)
        ps += [w, torch.zeros(S, 1, o, device=gen.device)]
    ps[4] *= 0.1
    return [p.requires_grad_() for p in ps]


def fwd(ps, x):
    w1, b1, w2, b2, w3, b3 = ps
    x = torch.relu(torch.baddbmm(b1, x, w1))
    x = torch.relu(torch.baddbmm(b2, x, w2))
    return torch.baddbmm(b3, x, w3)


def run(args, methods):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    n, T, E, V, cap = args.n, args.horizon, args.envs, args.vocab, args.capacity
    dirs = DIRS.to(dev)
    free = torch.stack(torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij"), -1).view(-1, 2)
    if args.targets == "corners":
        targets = torch.tensor([[0, 0], [0, n - 1], [n - 1, 0], [n - 1, n - 1]], device=dev)
    else:  # random fixed set of K cells
        g0 = torch.Generator(device=dev).manual_seed(123)
        targets = free[torch.randperm(len(free), device=dev, generator=g0)[: args.k]]
    M = len(methods)
    S = M * args.seeds
    mcode = torch.tensor([m for m in range(M) for _ in range(args.seeds)], device=dev)
    no_her = [methods.index(x) for x in ("none", "dial") if x in methods]
    ratio = torch.where(torch.isin(mcode, torch.tensor(no_her, device=dev)), 0.0, args.ratio)
    sp = mlp(S, 2, args.hidden, V, gen)                 # speaker Q_s(g, .)
    lq = mlp(S, 2 + V, args.hidden, 4, gen)             # listener Q_l(pos, m, .)
    lt = [p.detach().clone() for p in lq]
    opt = torch.optim.Adam(sp + lq, lr=args.lr)
    norm = lambda x: x.float() / (n - 1) * 2 - 1
    onehot = lambda m: torch.nn.functional.one_hot(m, V).float()
    lin = lambda pos, m: torch.cat([norm(pos), onehot(m)], -1)
    bP = torch.zeros(S, cap, T + 1, 2, dtype=torch.long, device=dev)
    bA = torch.zeros(S, cap, T, dtype=torch.long, device=dev)
    bG = torch.zeros(S, cap, 2, dtype=torch.long, device=dev)
    bM = torch.zeros(S, cap, dtype=torch.long, device=dev)
    ar = torch.arange(S, device=dev)[:, None]
    filled = ptr = 0
    curve = []
    is_m = lambda name: ((mcode == methods.index(name)) if name in methods else torch.zeros_like(mcode, dtype=torch.bool))[:, None]

    def speak(g, eps):
        m = fwd(sp, norm(g)).argmax(-1)
        return torch.where(torch.rand(m.shape, device=dev, generator=gen) < eps,
                           torch.randint(V, m.shape, device=dev, generator=gen), m)

    for it in range(args.iters):
        eps = max(0.05, 1 - it / (0.5 * args.iters))
        g = targets[torch.randint(len(targets), (S, E), device=dev, generator=gen)]
        pos = torch.full((S, E, 2), n // 2, device=dev)
        with torch.no_grad():
            m = speak(g, eps)
            P, A = [pos], []
            for t in range(T):
                a = fwd(lq, lin(pos, m)).argmax(-1)
                a = torch.where(torch.rand(a.shape, device=dev, generator=gen) < eps,
                                torch.randint(4, a.shape, device=dev, generator=gen), a)
                pos = (pos + dirs[a]).clamp(0, n - 1)
                P.append(pos); A.append(a)
        idx = (ptr + torch.arange(E, device=dev)) % cap
        bP[:, idx] = torch.stack(P, 2); bA[:, idx] = torch.stack(A, 2); bG[:, idx] = g; bM[:, idx] = m
        ptr = (ptr + E) % cap; filled = min(cap, filled + E)

        for _ in range(args.updates):
            B = args.batch
            ei = torch.randint(filled, (S, B), device=dev, generator=gen)
            t = torch.randint(T, (S, B), device=dev, generator=gen)
            p0, p1, a = bP[ar, ei, t], bP[ar, ei, t + 1], bA[ar, ei, t]
            g, m = bG[ar, ei], bM[ar, ei]
            fut = t + 1 + (torch.rand(S, B, device=dev, generator=gen) * (T - t)).long().clamp_max(T - 1 - t)
            z = bP[ar, ei, fut]
            rel = torch.rand(S, B, device=dev, generator=gen) < ratio[:, None]
            # on-target variants: z := a task target visited in the future (first such), if any
            fut_traj = bP[ar, ei]                                           # [S,B,T+1,2]
            is_tgt = (fut_traj[:, :, :, None, :] == targets).all(-1)       # [S,B,T+1,K]
            tt = torch.arange(T + 1, device=dev).view(1, 1, -1)
            later = (tt > t[..., None])[..., None] & is_tgt                 # visits after t
            any_later = later.any(-1)                                       # [S,B,T+1]
            has = any_later.any(-1)
            first_t = torch.where(any_later, tt.expand_as(any_later), T + 1).min(-1).values.clamp_max(T)
            zt = fut_traj.gather(2, first_t[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
            on = is_m("naive_on") | is_m("consistent_on") | is_m("dial_naive_on") | is_m("dial_cons_on")
            z = torch.where(on[..., None].expand_as(z), zt, z)
            rel = torch.where(on.expand_as(rel), rel & has, rel)
            goal = torch.where(rel[..., None], z, g)
            with torch.no_grad():
                m_cons = fwd(sp, norm(z)).argmax(-1)
            m_rand = torch.randint(V, m.shape, device=dev, generator=gen)
            msg = torch.where(rel & (is_m("consistent") | is_m("consistent_on")), m_cons, m)
            msg = torch.where(rel & is_m("shuffled"), m_rand, msg)
            r = (p1 == goal).all(-1).float()
            # DIAL students: differentiable straight-through Gumbel message from the speaker,
            # recomputed at update time from the original goal (dial, dial_naive_on) or from the
            # hindsight goal (dial_cons_on); listener TD gradients flow into the speaker.
            is_dial = is_m("dial") | is_m("dial_naive_on") | is_m("dial_cons_on")
            src = torch.where((rel & is_m("dial_cons_on"))[..., None], goal, g)
            vec = torch.nn.functional.gumbel_softmax(fwd(sp, norm(src)), tau=1.0, hard=True)
            vec = torch.where(is_dial[..., None], vec, onehot(msg))
            lv = lambda pos, v: torch.cat([norm(pos), v], -1)
            with torch.no_grad():
                nq = fwd(lq, lv(p1, vec.detach())).argmax(-1, keepdim=True)
                tq = fwd(lt, lv(p1, vec.detach())).gather(-1, nq).squeeze(-1)
                y = r + args.gamma * (1 - r) * tq
            q = fwd(lq, lv(p0, vec)).gather(-1, a[..., None]).squeeze(-1)
            l_loss = torch.nn.functional.smooth_l1_loss(q, y, reduction="sum") / B
            # speaker: original outcome plus (valid) hindsight on the listener's final cell
            # relabel the speaker's target to a uniformly random cell c and score whether the
            # listener visited c after hearing m: unbiased because the listener never sees g
            c = free[torch.randint(len(free), (S, B), device=dev, generator=gen)]
            traj = bP[ar, ei]
            hit = (traj == g[:, :, None]).all(-1).any(-1).float()
            hit_c = (traj == c[:, :, None]).all(-1).any(-1).float()
            sq = fwd(sp, norm(torch.cat([g, c], 1)))
            mm = torch.cat([m, m], 1)
            tgt = torch.cat([hit, hit_c], 1)
            s_loss = (((sq.gather(-1, mm[..., None]).squeeze(-1) - tgt) ** 2) * (~is_dial).float()).sum() / B
            opt.zero_grad(set_to_none=True)
            (l_loss + s_loss).backward()
            opt.step()
            with torch.no_grad():
                for p_, q_ in zip(lq, lt):
                    q_.lerp_(p_.detach(), args.tau)
        if (it + 1) % args.eval_every == 0:
            with torch.no_grad():
                B = 256
                g = targets[torch.randint(len(targets), (S, B), device=dev, generator=gen)]
                pos = torch.full((S, B, 2), n // 2, device=dev)
                m = fwd(sp, norm(g)).argmax(-1)
                done = torch.zeros(S, B, dtype=torch.bool, device=dev)
                for _ in range(T):
                    a = fwd(lq, lin(pos, m)).argmax(-1)
                    pos = torch.where(done[..., None], pos, (pos + dirs[a]).clamp(0, n - 1))
                    done |= (pos == g).all(-1)
                curve.append(done.float().mean(1).tolist())
    return mcode.tolist(), curve


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--n", type=int, default=9)
    pa.add_argument("--horizon", type=int, default=20)
    pa.add_argument("--vocab", type=int, default=4)
    pa.add_argument("--targets", default="corners")
    pa.add_argument("--k", type=int, default=8)
    pa.add_argument("--envs", type=int, default=16)
    pa.add_argument("--iters", type=int, default=400)
    pa.add_argument("--updates", type=int, default=8)
    pa.add_argument("--batch", type=int, default=128)
    pa.add_argument("--hidden", type=int, default=128)
    pa.add_argument("--lr", type=float, default=1e-3)
    pa.add_argument("--gamma", type=float, default=0.95)
    pa.add_argument("--tau", type=float, default=0.02)
    pa.add_argument("--ratio", type=float, default=0.8)
    pa.add_argument("--capacity", type=int, default=3000)
    pa.add_argument("--eval_every", type=int, default=40)
    pa.add_argument("--seeds", type=int, default=16)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--out", default="speaker_listener.json")
    args = pa.parse_args()
    methods = ["none", "naive", "consistent", "shuffled", "naive_on", "consistent_on", "dial", "dial_naive_on", "dial_cons_on"]
    t0 = time.time()
    mcode, curve = run(args, methods)
    c = torch.tensor(curve)
    for mi, name in enumerate(methods):
        cols = [i for i, x in enumerate(mcode) if x == mi]
        v = c[:, cols]
        print(f"  {name:10s}", " ".join(f"{x:.2f}" for x in v.mean(1).tolist()),
              f"| final {v[-1].mean():.3f} ± {v[-1].std() / len(cols) ** .5:.3f}  AUC {v.mean():.3f}")
    print(f"({time.time()-t0:.0f}s)")
    json.dump(dict(args=vars(args), methods=methods, mcode=mcode, curve=curve), open(args.out, "w"))
