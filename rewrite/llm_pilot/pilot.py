"""Communication-trap pilot with a teacher that writes hints and a small transformer student.

Task: a problem is (x, y) in Z_P. A hidden goal g in {0..K-1} picks one of K operations; the
reference answer is op_g(x, y). The teacher sees g and writes a two-token hint: a codeword for g
(with probability q, otherwise a uniform codeword) plus a filler token, in random order. The
student sees (x, y, hint) but not g, and answers one number. Codewords are arbitrary tokens, so
the student has to learn what they mean.

Training is iterated filtered self-training (sparse-reward supervised learning on the student's own
samples, as in STaR / RAFT / HIR), with a replay buffer:
  collect: sample answers a ~ pi(. | x, y, h) at temperature tau; r = [a == op_g(x, y)]
  achieved goal z: an operation j with op_j(x, y) == a (random one if several; none if no op)
  train:   each minibatch sample is relabeled with probability rho if it has an achieved goal;
           loss = mean_i r_i * -log pi(a_i | x_i, y_i, h_i)
     none     : rho = 0
     standard : relabeled sample = (x, y, h_original, a), r = 1   (hint written for g, not z)
     tchr     : relabeled sample = (x, y, h ~ teacher(z), a), r = 1 (teacher asked again)
"""
import argparse, json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--rule", default="standard", choices=["none", "standard", "tchr"])
p.add_argument("--rho", type=float, default=0.8)
p.add_argument("--q", type=float, default=1.0)
p.add_argument("--tau", type=float, default=1.0, help="sampling temperature during collection")
p.add_argument("--P", type=int, default=23)
p.add_argument("--ops", default="x,y,x+y,x*y", help="comma-separated ops; K = number of ops")
p.add_argument("--iters", type=int, default=1500)
p.add_argument("--collect", type=int, default=512)
p.add_argument("--updates", type=int, default=2)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--buffer", type=int, default=20000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--d", type=int, default=128)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--eval_every", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda")
p.add_argument("--out", default=None)
a = p.parse_args()

torch.manual_seed(a.seed)
dev = torch.device(a.device)
P = a.P
OPS = a.ops.split(",")
K = len(OPS)
NFILL = 8
# vocabulary: numbers 0..P-1 | SEP | EQ | K codewords | NFILL fillers
SEP, EQ = P, P + 1
CW0 = P + 2
FILL0 = CW0 + K
V = FILL0 + NFILL
perm = torch.randperm(K, device=dev)  # arbitrary goal -> codeword map, per seed


def op_values(x, y):
    """(N,) x, y -> (N, K) answers of every op."""
    env = {"x": x, "y": y}
    return torch.stack([eval(o, {}, env) % P for o in OPS], 1)


def teacher(g):
    """Hint tokens (N, 2) for goals g."""
    N = g.shape[0]
    noisy = torch.rand(N, device=dev) >= a.q
    word = torch.where(noisy, torch.randint(0, K, (N,), device=dev), g)
    cw = CW0 + perm[word]
    fill = FILL0 + torch.randint(0, NFILL, (N,), device=dev)
    swap = torch.rand(N, device=dev) < 0.5
    h1 = torch.where(swap, fill, cw)
    h2 = torch.where(swap, cw, fill)
    return torch.stack([h1, h2], 1)


def seq(x, y, h):
    N = x.shape[0]
    return torch.cat([x[:, None], y[:, None], torch.full((N, 1), SEP, device=dev), h,
                      torch.full((N, 1), EQ, device=dev)], 1)


class Student(nn.Module):
    def __init__(self, d, L, T=6):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, P)  # answer is a number
        self.register_buffer("mask", torch.triu(torch.full((T, T), float("-inf")), 1))

    def forward(self, s):
        h = self.tok(s) + self.pos[: s.shape[1]]
        h = self.tr(h, mask=self.mask[: s.shape[1], : s.shape[1]], is_causal=True)
        return self.head(self.ln(h[:, -1]))


net = Student(a.d, a.layers).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)

# replay buffer (ring)
B = a.buffer
buf = {k: torch.zeros(B, dtype=torch.long, device=dev) for k in ["x", "y", "g", "a", "z", "h1", "h2"]}
buf["r"] = torch.zeros(B, device=dev)
n_buf, ptr = 0, 0


def sample_problems(N):
    return (torch.randint(0, P, (N,), device=dev), torch.randint(0, P, (N,), device=dev),
            torch.randint(0, K, (N,), device=dev))


def achieved(x, y, ans):
    """On-target relabel goal: a random op whose answer equals ans, -1 if none."""
    hit = (op_values(x, y) == ans[:, None]).float()
    any_ = hit.sum(1) > 0
    z = torch.multinomial(hit + (~any_)[:, None].float(), 1)[:, 0]
    return torch.where(any_, z, torch.full_like(z, -1))


def plugin_mi(u, v, nu, nv):
    j = torch.zeros(nu, nv, device=dev)
    j.index_put_((u, v), torch.ones_like(u, dtype=torch.float), accumulate=True)
    j = j / j.sum()
    pu, pv = j.sum(1, keepdim=True), j.sum(0, keepdim=True)
    m = j > 0
    return float((j[m] * torch.log2(j[m] / (pu @ pv)[m])).sum())


@torch.no_grad()
def evaluate(N=8192):
    net.eval()
    x, y, g = sample_problems(N)
    vals = op_values(x, y)
    tgt = vals.gather(1, g[:, None])[:, 0]
    out = {}
    pred_true = net(seq(x, y, teacher(g))).argmax(1)
    out["acc_true"] = float((pred_true == tgt).float().mean())
    # shuffled: hint written for another problem's goal
    g_shuf = g[torch.randperm(N, device=dev)]
    out["acc_shuf"] = float((net(seq(x, y, teacher(g_shuf))).argmax(1) == tgt).float().mean())
    out["hint_use"] = out["acc_true"] - out["acc_shuf"]
    # same quantities under the sampling policy (probability mass on the reference answer)
    lp_t = F.softmax(net(seq(x, y, teacher(g))) / max(a.tau, 1e-6), 1)
    lp_s = F.softmax(net(seq(x, y, teacher(g_shuf))) / max(a.tau, 1e-6), 1)
    out["pacc_true"] = float(lp_t.gather(1, tgt[:, None]).mean())
    out["pacc_shuf"] = float(lp_s.gather(1, tgt[:, None]).mean())
    out["hint_use_sampled"] = out["pacc_true"] - out["pacc_shuf"]
    # counterfactual: hint for j != g; count only problems where op_j != op_g
    j = (g + torch.randint(1, K, (N,), device=dev)) % K
    hj = vals.gather(1, j[:, None])[:, 0]
    ok = hj != tgt
    pc = net(seq(x, y, teacher(j))).argmax(1)
    out["cf_follow"] = float((pc == hj)[ok].float().mean())
    out["cf_stay"] = float((pc == tgt)[ok].float().mean())
    # competence: with a perfect codeword for each op, how often is op_k computed
    perfect = CW0 + perm[g]
    hp = torch.stack([perfect, torch.full_like(perfect, FILL0)], 1)
    pp = net(seq(x, y, hp)).argmax(1)
    out["per_op_acc_perfect_hint"] = [float((pp == tgt)[g == k].float().mean()) for k in range(K)]
    # hint-blind default: which op does the greedy answer match, under shuffled hints
    ps = net(seq(x, y, teacher(g_shuf))).argmax(1)
    out["answer_is_op"] = [float((ps == vals[:, k]).float().mean()) for k in range(K)]
    net.train()
    return out


log = []
t0 = time.time()
mi_acc = {"KM": [], "GM": []}
for it in range(a.iters + 1):
    if it % a.eval_every == 0:
        e = evaluate()
        e["iter"] = it
        e["rollouts"] = it * a.collect
        e["I_KM"] = float(sum(mi_acc["KM"]) / max(1, len(mi_acc["KM"])))
        e["I_GM"] = float(sum(mi_acc["GM"]) / max(1, len(mi_acc["GM"])))
        mi_acc = {"KM": [], "GM": []}
        e["time"] = time.time() - t0
        log.append(e)
        print(f"[{a.rule} rho={a.rho} q={a.q} tau={a.tau} s={a.seed}] it {it} acc {e['acc_true']:.3f} "
              f"shuf {e['acc_shuf']:.3f} use {e['hint_use']:.3f} follow {e['cf_follow']:.3f} "
              f"stay {e['cf_stay']:.3f} use_s {e['hint_use_sampled']:.3f} I(K;M) {e['I_KM']:.2f} ops {['%.2f' % v for v in e['answer_is_op']]}",
              flush=True)
    if it == a.iters:
        break
    # collect
    with torch.no_grad():
        x, y, g = sample_problems(a.collect)
        h = teacher(g)
        logits = net(seq(x, y, h)) / max(a.tau, 1e-6)
        ans = torch.multinomial(F.softmax(logits, 1), 1)[:, 0]
        r = (ans == op_values(x, y).gather(1, g[:, None])[:, 0]).float()
        z = achieved(x, y, ans)
        idx = (ptr + torch.arange(a.collect, device=dev)) % B
        for k_, v_ in [("x", x), ("y", y), ("g", g), ("a", ans), ("z", z), ("h1", h[:, 0]), ("h2", h[:, 1]), ("r", r)]:
            buf[k_][idx] = v_
        ptr = (ptr + a.collect) % B
        n_buf = min(B, n_buf + a.collect)
    # train
    for _ in range(a.updates):
        i = torch.randint(0, n_buf, (a.batch,), device=dev)
        x, y, g, ans, z, r = buf["x"][i], buf["y"][i], buf["g"][i], buf["a"][i], buf["z"][i], buf["r"][i]
        h = torch.stack([buf["h1"][i], buf["h2"][i]], 1)
        relab = (torch.rand(a.batch, device=dev) < a.rho) & (z >= 0) if a.rule != "none" else torch.zeros_like(r, dtype=torch.bool)
        goal = torch.where(relab, z, g)
        if a.rule == "tchr":
            h = torch.where(relab[:, None], teacher(z.clamp(min=0)), h)
        w = torch.where(relab, torch.ones_like(r), r)
        # replay information: reward goal vs codeword over positively weighted samples
        cw = torch.where(h[:, 0] >= FILL0, h[:, 1], h[:, 0]) - CW0
        pos = w > 0
        if pos.sum() > 10:
            mi_acc["KM"].append(plugin_mi(goal[pos], cw[pos], K, K))
            mi_acc["GM"].append(plugin_mi(g, cw, K, K))
        logp = F.log_softmax(net(seq(x, y, h)), 1).gather(1, ans[:, None])[:, 0]
        loss = -(w * logp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

res = {"args": vars(a), "log": log, "final": log[-1]}
if a.out:
    with open(a.out, "w") as f:
        json.dump(res, f)
