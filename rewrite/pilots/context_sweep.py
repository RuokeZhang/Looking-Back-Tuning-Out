"""Does the best fixed relabeling rule depend on the context (maze size, slip, horizon)?"""
import torch, json, itertools, time, sys
from agents import Maze, Students, four_rooms, her_rule, DEFAULT
dev = torch.device("cuda")
RULES = [(s, r) for s in (1, 2, 3) for r in (0.2, 0.5, 0.8)] + [(1, 0.0), (1, 1.0)]
SEEDS = 12
CTX = [dict(n=n, slip=sl) for n in (9, 13, 17, 21) for sl in (0.0, 0.2, 0.4)]
out = []
t0 = time.time()
for ctx in CTX:
    gen = torch.Generator(device=dev).manual_seed(11)
    maze = Maze(four_rooms(ctx["n"]), dev, slip=ctx["slip"], gen=gen)
    cfg = dict(DEFAULT, horizon=4 * ctx["n"])
    S = len(RULES) * SEEDS
    st = Students(S, maze, cfg, gen)
    strat = torch.tensor([s for s, r in RULES for _ in range(SEEDS)], device=dev)
    ratio = torch.tensor([r for s, r in RULES for _ in range(SEEDS)], device=dev, dtype=torch.float)
    rule = her_rule(ratio, strat)
    ITERS = 300
    auc = torch.zeros(S, device=dev)
    for it in range(ITERS):
        st.collect(8, max(.1, 1 - it / (.5 * ITERS)))
        for _ in range(8): st.update(rule, 128)
        if (it + 1) % 30 == 0:
            succ = torch.stack([st.exact_return()[0] for _ in range(1 if ctx["slip"] == 0 else 4)]).mean(0)
            auc += succ / 10
    final = succ.view(len(RULES), SEEDS); a = auc.view(len(RULES), SEEDS)
    m, se = a.mean(1), a.std(1) / SEEDS ** .5
    best = int(m.argmax())
    rec = dict(ctx=ctx, rules=RULES, auc_mean=m.tolist(), auc_se=se.tolist(), final_mean=final.mean(1).tolist(), best=RULES[best])
    out.append(rec)
    print(ctx, "best", RULES[best], f"auc {m[best]:.3f}", "| HER(fut,.8)", f"{m[RULES.index((1,0.8))]:.3f}",
          "| none", f"{m[RULES.index((1,0.0))]:.3f}", f"({time.time()-t0:.0f}s)", flush=True)
    print("    ", " ".join(f"{s}{r}:{x:.2f}" for (s, r), x in zip(RULES, m.tolist())), flush=True)
json.dump(out, open("context_sweep.json", "w"))
