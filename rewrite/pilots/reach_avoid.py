"""Pilot: hindsight relabeling against a goal-aware defender (reach-avoid grid game).

Attacker A (learner, goal-conditioned double DQN) must reach target g. Defender D sees g and,
with probability p, steps along a shortest path toward g; otherwise it moves uniformly at random.
A is captured (episode ends, reward 0) if D is within Chebyshev distance 1. The control defender
is goal-blind: it chases A instead of heading to g.

Relabeling rules for A's replay (future strategy, ratio 0.8 unless noted):
  none      original goals only
  naive     standard HER
  weighted  HER with the one-step defender ratio pi_D(a_D|s,z)/pi_D(a_D|s,g)   (exact for TD)
  filtered  HER keeping only relabels for which D's directed move would have been the same
All students in one batched run; evaluation is Monte Carlo against the same defender.
"""
import argparse, json, math, time
import torch

DIRS = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0], [0, 0]])  # 4 moves + stay


class Game:
    def __init__(self, n, p, aware, device, gen):
        self.n, self.p, self.aware, self.dev, self.gen = n, p, aware, device, gen
        self.dirs = DIRS.to(device)
        c = n - 2
        self.targets = torch.tensor([[1, 1], [1, c], [c, 1], [c, c]], device=device)

    def clip(self, pos):
        return pos.clamp(1, self.n - 2)

    def d_probs(self, d, a, g):
        """Defender action distribution [.., 5]. aware: head to g; blind: chase attacker a."""
        tgt = g if self.aware else a
        cand = self.clip(d[..., None, :] + self.dirs)            # [...,5,2]
        dist = (cand - tgt[..., None, :]).abs().sum(-1).float()  # manhattan
        best = dist == dist.min(-1, keepdim=True).values
        greedy = best.float() / best.float().sum(-1, keepdim=True)
        return self.p * greedy + (1 - self.p) / 5

    def captured(self, a, d):
        return (a - d).abs().max(-1).values <= 1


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


def feats(a, d, g, n):
    return torch.cat([a, d, g], -1).float() / (n - 1) * 2 - 1


def run(args, methods, aware):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    game = Game(args.n, args.p, aware, dev, gen)
    M = len(methods)
    S = M * args.seeds
    mcode = torch.tensor([m for m in range(M) for _ in range(args.seeds)], device=dev)
    ratio = torch.tensor([0.0 if methods[m] == "none" else args.ratio for m in mcode.tolist()], device=dev)
    T, E, cap, n = args.horizon, args.envs, args.capacity, args.n
    ps = mlp(S, 6, args.hidden, 4, gen)
    tg = [p.detach().clone() for p in ps]
    opt = torch.optim.Adam(ps, lr=args.lr)
    bA = torch.zeros(S, cap, T + 1, 2, dtype=torch.long, device=dev)
    bD = torch.zeros(S, cap, T + 1, 2, dtype=torch.long, device=dev)
    bact = torch.zeros(S, cap, T, dtype=torch.long, device=dev)
    bdact = torch.zeros(S, cap, T, dtype=torch.long, device=dev)
    bdone = torch.zeros(S, cap, T, dtype=torch.bool, device=dev)   # captured at t+1
    bg = torch.zeros(S, cap, 2, dtype=torch.long, device=dev)
    ar = torch.arange(S, device=dev)[:, None]
    filled = ptr = 0
    curve = []

    def reset(B):
        a = torch.full((S, B, 2), n // 2, device=dev)
        d = torch.randint(1, n - 1, (S, B, 2), device=dev, generator=gen)
        far = (a - d).abs().max(-1).values <= 2
        d = torch.where(far[..., None], torch.full_like(d, 1), d)
        g = game.targets[torch.randint(4, (S, B), device=dev, generator=gen)]
        return a, d, g

    for it in range(args.iters):
        eps = max(0.1, 1 - it / (0.5 * args.iters))
        a, d, g = reset(E)
        As, Ds, acts, dacts, dones = [a], [d], [], [], []
        alive = torch.ones(S, E, dtype=torch.bool, device=dev)
        with torch.no_grad():
            for t in range(T):
                act = fwd(ps, feats(a, d, g, n)).argmax(-1)
                act = torch.where(torch.rand(act.shape, device=dev, generator=gen) < eps,
                                  torch.randint(4, act.shape, device=dev, generator=gen), act)
                pr = game.d_probs(d, a, g)
                dact = torch.multinomial(pr.view(-1, 5), 1, generator=gen).view(S, E)
                a2 = game.clip(a + game.dirs[act])
                d2 = game.clip(d + game.dirs[dact])
                cap_ = game.captured(a2, d2)
                # freeze after capture or success so buffers stay well defined
                stop = ~alive
                a2 = torch.where(stop[..., None], a, a2)
                d2 = torch.where(stop[..., None], d, d2)
                dones.append(cap_ & alive)
                alive = alive & ~cap_ & ~(a2 == g).all(-1)
                a, d = a2, d2
                As.append(a); Ds.append(d); acts.append(act); dacts.append(dact)
        idx = (ptr + torch.arange(E, device=dev)) % cap
        bA[:, idx] = torch.stack(As, 2); bD[:, idx] = torch.stack(Ds, 2)
        bact[:, idx] = torch.stack(acts, 2); bdact[:, idx] = torch.stack(dacts, 2)
        bdone[:, idx] = torch.stack(dones, 2); bg[:, idx] = g
        ptr = (ptr + E) % cap; filled = min(cap, filled + E)

        for _ in range(args.updates):
            B = args.batch
            ei = torch.randint(filled, (S, B), device=dev, generator=gen)
            t = torch.randint(T, (S, B), device=dev, generator=gen)
            a0, a1 = bA[ar, ei, t], bA[ar, ei, t + 1]
            d0, d1 = bD[ar, ei, t], bD[ar, ei, t + 1]
            act, dact, capd = bact[ar, ei, t], bdact[ar, ei, t], bdone[ar, ei, t]
            g = bg[ar, ei]
            fut = t + 1 + (torch.rand(S, B, device=dev, generator=gen) * (T - t)).long().clamp_max(T - 1 - t)
            z = bA[ar, ei, fut]
            rel = torch.rand(S, B, device=dev, generator=gen) < ratio[:, None]
            goal = torch.where(rel[..., None], z, g)
            w = torch.ones(S, B, device=dev)
            pz = game.d_probs(d0, a0, goal).gather(-1, dact[..., None]).squeeze(-1)
            pg = game.d_probs(d0, a0, g).gather(-1, dact[..., None]).squeeze(-1)
            iw = (pz / pg).clamp_max(args.clip)
            is_w = (mcode == methods.index("weighted"))[:, None] if "weighted" in methods else torch.zeros_like(rel)
            is_f = (mcode == methods.index("filtered"))[:, None] if "filtered" in methods else torch.zeros_like(rel)
            w = torch.where(rel & is_w, iw, w)
            # filtered: keep the relabel only if D's directed (greedy) move set is the same
            same = (game.d_probs(d0, a0, goal) - game.d_probs(d0, a0, g)).abs().sum(-1) < 1e-6
            w = torch.where(rel & is_f & ~same, torch.zeros_like(w), w)
            r = ((a1 == goal).all(-1) & ~capd).float()
            term = r.bool() | capd
            with torch.no_grad():
                nq = fwd(ps, feats(a1, d1, goal, n)).argmax(-1, keepdim=True)
                tq = fwd(tg, feats(a1, d1, goal, n)).gather(-1, nq).squeeze(-1)
                y = r + args.gamma * (~term).float() * tq
            q = fwd(ps, feats(a0, d0, goal, n)).gather(-1, act[..., None]).squeeze(-1)
            loss = (w * torch.nn.functional.smooth_l1_loss(q, y, reduction="none")).sum() / B
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p, q_ in zip(ps, tg):
                    q_.lerp_(p.detach(), args.tau)
        if (it + 1) % args.eval_every == 0:
            curve.append(evaluate(ps, game, args, reset, S).tolist())
    return mcode.tolist(), curve


@torch.no_grad()
def evaluate(ps, game, args, reset, S, B=256):
    a, d, g = reset(B)
    alive = torch.ones(S, B, dtype=torch.bool, device=a.device)
    win = torch.zeros_like(alive)
    for t in range(args.horizon):
        act = fwd(ps, feats(a, d, g, args.n)).argmax(-1)
        dact = torch.multinomial(game.d_probs(d, a, g).view(-1, 5), 1, generator=game.gen).view(a.shape[:2])
        a = torch.where(alive[..., None], game.clip(a + game.dirs[act]), a)
        d = torch.where(alive[..., None], game.clip(d + game.dirs[dact]), d)
        cap_ = game.captured(a, d) & alive
        alive &= ~cap_
        hit = (a == g).all(-1) & alive
        win |= hit
        alive &= ~hit
    return win.float().mean(1)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--n", type=int, default=11)
    pa.add_argument("--p", type=float, default=0.8)
    pa.add_argument("--horizon", type=int, default=30)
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
    pa.add_argument("--seeds", type=int, default=8)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--clip", type=float, default=1e9)
    pa.add_argument("--out", default="reach_avoid.json")
    args = pa.parse_args()
    methods = ["none", "naive", "weighted", "filtered"]
    res = {}
    t0 = time.time()
    for aware in (True, False):
        mcode, curve = run(args, methods, aware)
        c = torch.tensor(curve)  # [evals, S]
        key = "aware" if aware else "blind"
        res[key] = dict(mcode=mcode, curve=curve)
        print(f"== defender {key}  ({time.time()-t0:.0f}s)")
        for m, name in enumerate(methods):
            cols = [i for i, x in enumerate(mcode) if x == m]
            v = c[:, cols]
            print(f"  {name:9s}", " ".join(f"{x:.2f}" for x in v.mean(1).tolist()),
                  f"| final {v[-1].mean():.3f} ± {v[-1].std() / len(cols) ** .5:.3f}  AUC {v.mean():.3f}")
    json.dump(dict(args=vars(args), methods=methods, res=res), open(args.out, "w"))
