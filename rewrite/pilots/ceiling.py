"""Noise ceiling: two independent long continuations per (student, ratio). How reproducible are
per-student between-ratio differences, compared with population-mean differences?"""
import torch, json, sys
from agents import Maze, Students, four_rooms, her_rule, DEFAULT
dev = torch.device("cuda"); gen = torch.Generator(device=dev).manual_seed(7)
maze = Maze(four_rooms(13), dev)
N, ratios, LONG = 32, [0, .2, .5, .8, 1.], 100
R = len(ratios); TOTAL = 300
base = Students(N, maze, DEFAULT, gen)
rule = her_rule(torch.full((N,), .5, device=dev), torch.ones(N, dtype=torch.long, device=dev))
eps = lambda it: max(.1, 1 - it / (.5 * TOTAL))
def train(st, rule, it0, n):
    for it in range(it0, it0 + n):
        st.collect(8, eps(it))
        for _ in range(8): st.update(rule, 128)
out = {}
it = 0
for c in (20, 120, 200):
    train(base, rule, it, c - it); it = c
    idx = [i for i in range(N) for _ in range(R)]
    rv = torch.tensor([r for _ in range(N) for r in ratios], device=dev)
    br = her_rule(rv, torch.ones(N * R, dtype=torch.long, device=dev))
    reps = []
    for rep in range(2):
        L = base.branch(idx); train(L, br, c, LONG); reps.append(L.exact_return()[1].view(N, R))
    a, b = reps
    da = a - a.mean(1, keepdim=True); db = b - b.mean(1, keepdim=True)
    per_student = ((da * db).sum(1) / (da.norm(dim=1) * db.norm(dim=1)).clamp_min(1e-9)).mean().item()
    pop = torch.corrcoef(torch.stack([a.mean(0), b.mean(0)]))[0, 1].item()
    sd_within = (a - b).std().item() / 2**.5
    sd_ratio_effect = a.mean(0).std().item()
    out[c] = dict(per_student_rep_corr=per_student, population_rep_corr=pop, noise_sd=sd_within,
                  ratio_effect_sd=sd_ratio_effect, mean_a=a.mean(0).tolist(), mean_b=b.mean(0).tolist())
    print(c, {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in out[c].items()}, flush=True)
json.dump(out, open("ceiling.json", "w"))
