"""Batched goal-conditioned DQN + HER on a four-rooms grid, many agents in parallel on one GPU.

Every agent (index s) has its own network, target network, replay buffer and relabeling
parameters. Agents differ only in their relabeling configuration and seed, so a sweep over
relabeling rules is a single batched run.
"""
import argparse, json, math, time
import torch

DIRS = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]])


def make_grid(n=13):
    wall = torch.zeros(n, n, dtype=torch.bool)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    m = n // 2
    wall[m, :] = True
    wall[:, m] = True
    for (r, c) in [(m, m // 2), (m, m + (n - m) // 2), (m // 2, m), (m + (n - m) // 2, m)]:
        wall[r, c] = False
    return wall


class Maze:
    def __init__(self, n, device):
        self.n = n
        self.wall = make_grid(n).to(device)
        self.dirs = DIRS.to(device)
        free = (~self.wall).nonzero()
        m = n // 2
        self.starts = free[(free[:, 0] < m) & (free[:, 1] < m)]          # top-left room
        self.orig_goals = free[(free[:, 0] > m) & (free[:, 1] > m)]      # bottom-right room
        self.device = device

    def step(self, pos, a):
        nxt = pos + self.dirs[a]
        blocked = self.wall[nxt[..., 0], nxt[..., 1]]
        return torch.where(blocked[..., None], pos, nxt)

    def sample(self, pool, shape, gen):
        idx = torch.randint(len(pool), shape, device=self.device, generator=gen)
        return pool[idx]


class BatchedMLP(torch.nn.Module):
    def __init__(self, S, din, h, dout, gen):
        super().__init__()
        def lin(i, o):
            w = torch.randn(S, i, o, generator=gen, device=gen.device) * math.sqrt(2 / i)
            return torch.nn.Parameter(w), torch.nn.Parameter(torch.zeros(S, 1, o, device=gen.device))
        self.w1, self.b1 = lin(din, h)
        self.w2, self.b2 = lin(h, h)
        self.w3, self.b3 = lin(h, dout)
        with torch.no_grad():
            self.w3.mul_(0.1)

    def forward(self, x):  # x [S,B,din]
        x = torch.relu(torch.baddbmm(self.b1, x, self.w1))
        x = torch.relu(torch.baddbmm(self.b2, x, self.w2))
        return torch.baddbmm(self.b3, x, self.w3)


def feats(pos, goal, n):
    return torch.cat([pos, goal], -1).float() / (n - 1) * 2 - 1


def run(cfgs, args):
    dev = torch.device("cuda")
    S = len(cfgs)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    env = Maze(args.n, dev)
    T, E, n = args.horizon, args.envs, args.n
    q = BatchedMLP(S, 4, args.hidden, 4, gen)
    qt = BatchedMLP(S, 4, args.hidden, 4, gen)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    ratio = torch.tensor([c["ratio"] for c in cfgs], device=dev)          # P(relabel)
    strat = torch.tensor([c["strategy"] for c in cfgs], device=dev)       # 0 future, 1 final, 2 episode
    cap = args.capacity
    buf_s = torch.zeros(S, cap, T + 1, 2, dtype=torch.long, device=dev)
    buf_a = torch.zeros(S, cap, T, dtype=torch.long, device=dev)
    buf_g = torch.zeros(S, cap, 2, dtype=torch.long, device=dev)
    filled = 0
    ptr = 0
    curve = []
    ar = torch.arange(S, device=dev)[:, None]
    for it in range(args.iters):
        eps = max(args.eps_min, 1 - it / (0.5 * args.iters))
        # ---- collect E episodes per agent
        pos = env.sample(env.starts, (S, E), gen)
        goal = env.sample(env.orig_goals, (S, E), gen)
        traj = [pos]
        acts = []
        with torch.no_grad():
            for t in range(T):
                qa = q(feats(pos, goal, n))
                a = qa.argmax(-1)
                rnd = torch.randint(4, a.shape, device=dev, generator=gen)
                a = torch.where(torch.rand(a.shape, device=dev, generator=gen) < eps, rnd, a)
                pos = env.step(pos, a)
                traj.append(pos)
                acts.append(a)
        traj = torch.stack(traj, 2)
        acts = torch.stack(acts, 2)
        idx = (ptr + torch.arange(E, device=dev)) % cap
        buf_s[:, idx] = traj
        buf_a[:, idx] = acts
        buf_g[:, idx] = goal
        ptr = (ptr + E) % cap
        filled = min(cap, filled + E)
        # ---- updates
        for _ in range(args.updates):
            B = args.batch
            ei = torch.randint(filled, (S, B), device=dev, generator=gen)
            t = torch.randint(T, (S, B), device=dev, generator=gen)
            s0 = buf_s[ar, ei, t]
            s1 = buf_s[ar, ei, t + 1]
            a = buf_a[ar, ei, t]
            g = buf_g[ar, ei]
            u = torch.rand(S, B, device=dev, generator=gen)
            fut_t = t + 1 + (torch.rand(S, B, device=dev, generator=gen) * (T - t)).long().clamp_max(T - 1 - t)
            ep_t = torch.randint(T + 1, (S, B), device=dev, generator=gen)
            rt = torch.where(strat[:, None] == 0, fut_t, torch.where(strat[:, None] == 1, torch.full_like(t, T), ep_t))
            hg = buf_s[ar, ei, rt]
            relabel = u < ratio[:, None]
            g = torch.where(relabel[..., None], hg, g)
            r = (s1 == g).all(-1).float()
            with torch.no_grad():
                nq = q(feats(s1, g, n)).argmax(-1, keepdim=True)
                tq = qt(feats(s1, g, n)).gather(-1, nq).squeeze(-1)
                y = r + args.gamma * (1 - r) * tq
            qs = q(feats(s0, g, n)).gather(-1, a[..., None]).squeeze(-1)
            loss = torch.nn.functional.smooth_l1_loss(qs, y, reduction="sum") / B
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p, pt in zip(q.parameters(), qt.parameters()):
                    pt.lerp_(p, args.tau)
        if (it + 1) % args.eval_every == 0:
            curve.append(evaluate(q, env, args, gen).tolist())
    return curve


@torch.no_grad()
def evaluate(q, env, args, gen, episodes=64):
    S = q.w1.shape[0]
    dev = q.w1.device
    pos = env.sample(env.starts, (S, episodes), gen)
    goal = env.sample(env.orig_goals, (S, episodes), gen)
    done = torch.zeros(S, episodes, dtype=torch.bool, device=dev)
    for _ in range(args.horizon):
        a = q(feats(pos, goal, args.n)).argmax(-1)
        pos = torch.where(done[..., None], pos, env.step(pos, a))
        done |= (pos == goal).all(-1)
    return done.float().mean(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--capacity", type=int, default=2000)
    p.add_argument("--eps_min", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=20)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="sweep.json")
    args = p.parse_args()
    cfgs = []
    for strategy in (0, 1, 2):
        for ratio in ((0.0, 0.2, 0.5, 0.8, 1.0) if strategy == 0 else (0.5, 0.8)):
            for s in range(args.seeds):
                cfgs.append(dict(strategy=strategy, ratio=ratio, seed=s))
    t0 = time.time()
    curve = run(cfgs, args)
    out = dict(args=vars(args), cfgs=cfgs, curve=curve, seconds=time.time() - t0)
    json.dump(out, open(args.out, "w"))
    import collections
    agg = collections.defaultdict(list)
    for i, c in enumerate(cfgs):
        agg[(c["strategy"], c["ratio"])].append([row[i] for row in curve])
    for k, v in agg.items():
        v = torch.tensor(v)
        m = v.mean(0)
        print(k, " ".join(f"{x:.2f}" for x in m.tolist()), f"| final {m[-1]:.3f} ± {v[:, -1].std() / len(v) ** .5:.3f}")
    print(f"{time.time() - t0:.0f}s")
