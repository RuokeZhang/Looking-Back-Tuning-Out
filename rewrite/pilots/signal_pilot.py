"""Does a short-horizon signal predict which relabel ratio is better in the long run?

Train base students with HER(future, 0.5). At checkpoints, branch each student into R ratios.
Short arm: k updates on the frozen buffer, common random numbers across ratios. Record
  dJ_succ  exact greedy success change      (true-return teacher signal, e.g. ERO / L2T)
  dJ_disc  exact discounted-success change
  dV       student's own original-goal value change (bootstrapped signal)
  dV_w     change of a witness value: Q_w evaluated at the student's greedy actions, where Q_w
           is a separate network trained on the same buffer by a fixed rule (cannot be inflated
           directly by the ratio choice)
Long arm: continue full training (collect + update) for L iterations at each ratio -> J_long.
Report per checkpoint: fraction of exact zeros of dJ, and Spearman correlation across ratios
(within student) between each short signal and J_long.
"""
import argparse, json, time
import torch
from agents import Maze, Students, four_rooms, her_rule, DEFAULT

p = argparse.ArgumentParser()
p.add_argument("--students", type=int, default=16)
p.add_argument("--ckpts", default="20,60,120,200")
p.add_argument("--k", type=int, default=50)
p.add_argument("--long", type=int, default=100)
p.add_argument("--ratios", default="0,0.2,0.5,0.8,1.0")
p.add_argument("--episodes", type=int, default=8)
p.add_argument("--updates", type=int, default=8)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--out", default="signal_pilot.json")
a = p.parse_args()

dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(a.seed)
maze = Maze(four_rooms(13), dev)
ratios = [float(x) for x in a.ratios.split(",")]
R = len(ratios)
N = a.students
base = Students(N, maze, DEFAULT, gen)
rule = her_rule(torch.full((N,), 0.5, device=dev), torch.ones(N, dtype=torch.long, device=dev))
TOTAL = max(int(c) for c in a.ckpts.split(",")) + a.long


def eps_at(it):
    return max(0.1, 1 - it / (0.5 * TOTAL))


def train(st, rule, it0, iters):
    for it in range(it0, it0 + iters):
        st.collect(a.episodes, eps_at(it))
        for _ in range(a.updates):
            st.update(rule, a.batch)


def spearman(x, y):
    rx = x.argsort(-1).argsort(-1).float()
    ry = y.argsort(-1).argsort(-1).float()
    rx = rx - rx.mean(-1, keepdim=True)
    ry = ry - ry.mean(-1, keepdim=True)
    den = (rx.norm(dim=-1) * ry.norm(dim=-1)).clamp_min(1e-9)
    return (rx * ry).sum(-1) / den  # nan-free; constant vectors -> 0


@torch.no_grad()
def witness_value(st, wit):
    mz = st.maze
    free = mz.free
    gl = mz.orig_goals
    pos = free[:, None].expand(-1, len(gl), -1).reshape(1, -1, 2).expand(st.S, -1, -1).contiguous()
    goal = gl[None].expand(len(free), -1, -1).reshape(1, -1, 2).expand(st.S, -1, -1).contiguous()
    act = st.q(pos, goal).argmax(-1, keepdim=True)
    return wit.q(pos, goal).gather(-1, act).squeeze(-1).mean(1)


results = []
it = 0
t0 = time.time()
for c in sorted(int(x) for x in a.ckpts.split(",")):
    train(base, rule, it, c - it)
    it = c
    # witness: copy of base trained further on the same buffer with fixed HER(0.5), no new data
    wit = base.branch(list(range(N)))
    for _ in range(a.k):
        wit.update(rule, a.batch)
    idx = [i for i in range(N) for _ in range(R)]
    rv = torch.tensor([r for _ in range(N) for r in ratios], device=dev)
    strat = torch.ones(N * R, dtype=torch.long, device=dev)
    br_rule = her_rule(rv, strat)
    wit_rep = wit.branch(idx)
    # ---- short arm with common random numbers across the R branches of each student
    short = base.branch(idx)
    J0s, J0d = short.exact_return()
    V0 = short.value_estimate()
    W0 = witness_value(short, wit_rep)
    for _ in range(a.k):
        nz = short.draw_noise(a.batch)
        nz = {key: v.view(N, R, -1)[:, :1].expand(-1, R, -1).reshape(N * R, -1) for key, v in nz.items()}
        short.update(br_rule, a.batch, nz)
    J1s, J1d = short.exact_return()
    V1 = short.value_estimate()
    W1 = witness_value(short, wit_rep)
    # ---- long arm
    long = base.branch(idx)
    train(long, br_rule, c, a.long)
    JLs, JLd = long.exact_return()
    view = lambda x: x.view(N, R)
    rec = dict(ckpt=c, ratios=ratios, base_success=view(J0s)[:, 0].tolist())
    sig = dict(dJ_succ=view(J1s - J0s), dJ_disc=view(J1d - J0d), dV=view(V1 - V0), dV_w=view(W1 - W0))
    target = view(JLd)
    rec["long_disc"] = target.tolist()
    rec["long_succ"] = view(JLs).tolist()
    for name, s in sig.items():
        rec[name] = s.tolist()
        rec[name + "_zero_frac"] = (s.abs() < 1e-9).float().mean().item()
        rec[name + "_spearman"] = spearman(s, target).mean().item()
        # does the signal's argmax ratio match the long-run argmax ratio?
        rec[name + "_top_match"] = (s.argmax(1) == target.argmax(1)).float().mean().item()
    # oracle-free reference: always pick the best ratio on average across students
    rec["best_fixed_ratio"] = ratios[int(target.mean(0).argmax())]
    rec["mean_long_by_ratio"] = target.mean(0).tolist()
    results.append(rec)
    print(f"ckpt {c:4d} base succ {view(J0s)[:,0].mean():.2f} | long-run disc by ratio "
          + " ".join(f"{x:.3f}" for x in target.mean(0).tolist()))
    for name in sig:
        print(f"   {name:8s} zeros {rec[name+'_zero_frac']:.2f}  spearman {rec[name+'_spearman']:+.2f}  top-match {rec[name+'_top_match']:.2f}")
    print(f"   ({time.time()-t0:.0f}s)", flush=True)
json.dump(dict(args=vars(a), results=results), open(a.out, "w"))
