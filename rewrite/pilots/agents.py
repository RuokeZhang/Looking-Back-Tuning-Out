"""Batched goal-conditioned DQN+HER students on grid mazes, with branching for meta-signal studies.

S students live in one set of batched tensors. Each has its own Q network, target network,
Adam state and replay buffer. `branch(idx)` builds a new population whose slot j copies slot
idx[j] of this population, so one checkpoint can be continued under several relabeling rules
with common random numbers.
"""
import math
import torch

DIRS = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]])


def four_rooms(n=13, doors=None):
    wall = torch.zeros(n, n, dtype=torch.bool)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    m = n // 2
    wall[m, :] = True
    wall[:, m] = True
    if doors is None:
        doors = [(m, m // 2), (m, m + (n - m) // 2), (m // 2, m), (m + (n - m) // 2, m)]
    for (r, c) in doors:
        wall[r, c] = False
    return wall


class Maze:
    """Grid maze. Starts in one room, original goals in the opposite room."""

    def __init__(self, wall, device, start_room=(0, 0), goal_room=(1, 1), slip=0.0, gen=None):
        self.slip, self.gen = slip, gen
        self.wall = wall.to(device)
        self.n = wall.shape[0]
        self.dirs = DIRS.to(device)
        m = self.n // 2
        free = (~self.wall).nonzero()

        def room(rc):
            r = (free[:, 0] < m) if rc[0] == 0 else (free[:, 0] > m)
            c = (free[:, 1] < m) if rc[1] == 0 else (free[:, 1] > m)
            return free[r & c]

        self.starts = room(start_room)
        self.orig_goals = room(goal_room)
        self.free = free
        self.device = device

    def step(self, pos, a):
        if self.slip > 0:
            rnd = torch.randint(4, a.shape, device=a.device, generator=self.gen)
            a = torch.where(torch.rand(a.shape, device=a.device, generator=self.gen) < self.slip, rnd, a)
        nxt = pos + self.dirs[a]
        blocked = self.wall[nxt[..., 0], nxt[..., 1]]
        return torch.where(blocked[..., None], pos, nxt)


def feats(pos, goal, n):
    return torch.cat([pos, goal], -1).float() / (n - 1) * 2 - 1


class Students:
    def __init__(self, S, maze, cfg, gen, init=True):
        self.S, self.maze, self.cfg, self.gen = S, maze, cfg, gen
        dev = maze.device
        h, T, cap = cfg["hidden"], cfg["horizon"], cfg["capacity"]
        self.T, self.cap = T, cap
        shapes = [(4, h), (1, h), (h, h), (1, h), (h, 4), (1, 4)]
        if init:
            self.params = []
            for i, (a, b) in enumerate(shapes):
                if i % 2 == 0:
                    w = torch.randn(S, a, b, device=dev, generator=gen) * math.sqrt(2 / a)
                    if i == 4:
                        w *= 0.1
                else:
                    w = torch.zeros(S, a, b, device=dev)
                self.params.append(w.requires_grad_())
            self.target = [p.detach().clone() for p in self.params]
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]
            self.step_count = torch.zeros(S, device=dev)
            self.buf_s = torch.zeros(S, cap, T + 1, 2, dtype=torch.long, device=dev)
            self.buf_a = torch.zeros(S, cap, T, dtype=torch.long, device=dev)
            self.buf_g = torch.zeros(S, cap, 2, dtype=torch.long, device=dev)
            self.filled = 0
            self.ptr = 0

    # ------------------------------------------------------------------ networks
    @staticmethod
    def forward(params, x):
        w1, b1, w2, b2, w3, b3 = params
        x = torch.relu(torch.baddbmm(b1, x, w1))
        x = torch.relu(torch.baddbmm(b2, x, w2))
        return torch.baddbmm(b3, x, w3)

    def q(self, pos, goal, params=None):
        return self.forward(self.params if params is None else params, feats(pos, goal, self.maze.n))

    # ------------------------------------------------------------------ branching
    def branch(self, idx):
        idx = torch.as_tensor(idx, device=self.maze.device)
        new = Students(len(idx), self.maze, self.cfg, self.gen, init=False)
        new.params = [p.detach()[idx].clone().requires_grad_() for p in self.params]
        new.target = [p[idx].clone() for p in self.target]
        new.m = [p[idx].clone() for p in self.m]
        new.v = [p[idx].clone() for p in self.v]
        new.step_count = self.step_count[idx].clone()
        new.buf_s, new.buf_a, new.buf_g = self.buf_s[idx].clone(), self.buf_a[idx].clone(), self.buf_g[idx].clone()
        new.filled, new.ptr = self.filled, self.ptr
        return new

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def collect(self, episodes, eps):
        mz, dev, gen, S = self.maze, self.maze.device, self.gen, self.S
        pos = mz.starts[torch.randint(len(mz.starts), (S, episodes), device=dev, generator=gen)]
        goal = mz.orig_goals[torch.randint(len(mz.orig_goals), (S, episodes), device=dev, generator=gen)]
        traj, acts = [pos], []
        for _ in range(self.T):
            a = self.q(pos, goal).argmax(-1)
            rnd = torch.randint(4, a.shape, device=dev, generator=gen)
            a = torch.where(torch.rand(a.shape, device=dev, generator=gen) < eps, rnd, a)
            pos = mz.step(pos, a)
            traj.append(pos)
            acts.append(a)
        idx = (self.ptr + torch.arange(episodes, device=dev)) % self.cap
        self.buf_s[:, idx] = torch.stack(traj, 2)
        self.buf_a[:, idx] = torch.stack(acts, 2)
        self.buf_g[:, idx] = goal
        self.ptr = (self.ptr + episodes) % self.cap
        self.filled = min(self.cap, self.filled + episodes)

    # ------------------------------------------------------------------ learning
    def sample(self, B, noise=None):
        """Draw a minibatch and every candidate goal for it. `noise` lets branches share randomness."""
        dev, S, T = self.maze.device, self.S, self.T
        if noise is None:
            noise = self.draw_noise(B)
        ar = torch.arange(S, device=dev)[:, None]
        ei = (noise["e"] * self.filled).long()
        t = (noise["t"] * T).long()
        fut = t + 1 + (noise["f"] * (T - t)).long().clamp_max(T - 1 - t)
        s0, s1, a = self.buf_s[ar, ei, t], self.buf_s[ar, ei, t + 1], self.buf_a[ar, ei, t]
        cands = torch.stack([
            self.buf_g[ar, ei],                     # 0 original goal
            self.buf_s[ar, ei, fut],                # 1 future achieved state
            self.buf_s[ar, ei, T],                  # 2 final achieved state
            self.buf_s[ar, ei, (noise["p"] * (T + 1)).long()],  # 3 any state of the episode
        ], 2)
        return dict(s0=s0, s1=s1, a=a, cands=cands, t=t, fut=fut, u=noise["u"])

    def draw_noise(self, B):
        dev, gen = self.maze.device, self.gen
        return {k: torch.rand(self.S, B, device=dev, generator=gen) for k in "etfpu"}

    def td_loss(self, batch, goal, weight=None, params=None):
        cfg = self.cfg
        params = self.params if params is None else params
        r = (batch["s1"] == goal).all(-1).float()
        with torch.no_grad():
            nq = self.q(batch["s1"], goal, params).argmax(-1, keepdim=True)
            tq = self.q(batch["s1"], goal, self.target).gather(-1, nq).squeeze(-1)
            y = r + cfg["gamma"] * (1 - r) * tq
        qs = self.q(batch["s0"], goal, params).gather(-1, batch["a"][..., None]).squeeze(-1)
        per = torch.nn.functional.smooth_l1_loss(qs, y, reduction="none")
        if weight is None:
            return per.mean(1).sum()
        return (per * weight).sum(1).sum() / weight.shape[1]

    def adam_step(self, grads):
        cfg = self.cfg
        b1, b2, lr = 0.9, 0.999, cfg["lr"]
        self.step_count += 1
        with torch.no_grad():
            c1 = (1 - b1 ** self.step_count).view(-1, 1, 1)
            c2 = (1 - b2 ** self.step_count).view(-1, 1, 1)
            for p, g, m, v in zip(self.params, grads, self.m, self.v):
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(lr * (m / c1) / ((v / c2).sqrt() + 1e-8))
            for p, pt in zip(self.params, self.target):
                pt.lerp_(p.detach(), cfg["tau"])

    def update(self, choose_goal, B, noise=None):
        """choose_goal(batch) -> goals [S,B,2] (and optional weights)."""
        batch = self.sample(B, noise)
        out = choose_goal(batch)
        goal, weight = out if isinstance(out, tuple) else (out, None)
        loss = self.td_loss(batch, goal, weight)
        grads = torch.autograd.grad(loss, self.params)
        self.adam_step(grads)
        return batch

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def exact_return(self, maze=None):
        """Exact greedy success over every start x original-goal pair (deterministic maze)."""
        mz = maze or self.maze
        st, gl = mz.starts, mz.orig_goals
        pos = st[:, None].expand(-1, len(gl), -1).reshape(1, -1, 2).expand(self.S, -1, -1).contiguous()
        goal = gl[None].expand(len(st), -1, -1).reshape(1, -1, 2).expand(self.S, -1, -1).contiguous()
        done = torch.zeros(pos.shape[:2], dtype=torch.bool, device=pos.device)
        steps = torch.zeros(pos.shape[:2], device=pos.device)
        for _ in range(self.T):
            a = self.q(pos, goal).argmax(-1)
            pos = torch.where(done[..., None], pos, mz.step(pos, a))
            steps += (~done).float()
            done |= (pos == goal).all(-1)
        # discounted success, a smooth-ish return that rewards faster arrival
        disc = torch.where(done, self.cfg["gamma"] ** (steps - 1), torch.zeros_like(steps))
        return done.float().mean(1), disc.mean(1)

    @torch.no_grad()
    def value_estimate(self, params=None, maze=None):
        """Student's own (bootstrapped) estimate of original-goal value from the start states."""
        mz = maze or self.maze
        st, gl = mz.starts, mz.orig_goals
        pos = st[:, None].expand(-1, len(gl), -1).reshape(1, -1, 2).expand(self.S, -1, -1).contiguous()
        goal = gl[None].expand(len(st), -1, -1).reshape(1, -1, 2).expand(self.S, -1, -1).contiguous()
        return self.q(pos, goal, params).max(-1).values.mean(1)


def her_rule(ratio, strategy):
    """Fixed HER: relabel with probability `ratio` (per student) to candidate `strategy` (1,2,3)."""
    def choose(batch):
        rel = batch["u"] < ratio[:, None]
        g = batch["cands"][:, :, 0]
        alt = batch["cands"].gather(2, strategy.view(-1, 1, 1, 1).expand(-1, g.shape[1], 1, 2)).squeeze(2)
        return torch.where(rel[..., None], alt, g)
    return choose


DEFAULT = dict(hidden=128, horizon=50, capacity=2000, gamma=0.95, lr=1e-3, tau=0.02)
