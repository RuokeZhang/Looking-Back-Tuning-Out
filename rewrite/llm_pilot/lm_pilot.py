"""Same pilot with a pretrained language model (SmolLM2-360M-Instruct + LoRA) answering in text.

Problem: "x = 7, y = 12." Hidden goal g picks one of: x, y, x+y, x*y (plain integers). The teacher writes a hint for g.
  --hints code    : "Hint: <codeword> <filler>." with arbitrary words (no prior meaning; protocol must form)
  --hints natural : "Hint: add the two numbers." etc. (already meaningful to a pretrained model)
The student generates an answer; achieved goal z = an op whose value equals the parsed integer. Training is the same
filtered self-training with replay and relabeling as pilot.py (none / standard / tchr), with LoRA on all linear layers.
"""
import argparse, json, random, re, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

p = argparse.ArgumentParser()
p.add_argument("--rule", default="standard", choices=["none", "standard", "tchr", "canon_rel", "canon"])
p.add_argument("--hints", default="code", choices=["code", "natural"])
p.add_argument("--rho", type=float, default=0.8)
p.add_argument("--q", type=float, default=1.0)
p.add_argument("--tau", type=float, default=1.0)
p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
p.add_argument("--iters", type=int, default=300)
p.add_argument("--collect", type=int, default=128)
p.add_argument("--updates", type=int, default=2)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--buffer", type=int, default=4096)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--eval_every", type=int, default=25)
p.add_argument("--eval_n", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)
a = p.parse_args()

random.seed(a.seed)
torch.manual_seed(a.seed)
dev = torch.device("cuda")
OPS = [lambda x, y: x, lambda x, y: y, lambda x, y: x + y, lambda x, y: x * y]
K = len(OPS)
NATURAL = ["Hint: give the first number.", "Hint: give the second number.",
           "Hint: add the two numbers.", "Hint: multiply the two numbers."]
CODE = ["alpha", "bravo", "charlie", "delta"]
FILL = ["echo", "golf", "hotel", "india", "kilo", "lima", "mike", "oscar"]
perm = list(range(K))
random.shuffle(perm)


def teacher(g):
    w = g if random.random() < a.q else random.randrange(K)
    if a.hints == "natural":
        return NATURAL[w]
    t = [CODE[perm[w]], random.choice(FILL)]
    random.shuffle(t)
    return f"Hint: {t[0]} {t[1]}."


def problem():
    while True:
        x, y = random.randint(2, 12), random.randint(2, 12)
        vals = [o(x, y) for o in OPS]
        if len(set(vals)) == K:
            return x, y, random.randrange(K)


def prompt(x, y, h):
    return f"Compute the requested quantity.\nx = {x}, y = {y}. {h}\nAnswer:"


tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev)
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear", lora_dropout=0.0))
opt = torch.optim.AdamW([q_ for q_ in model.parameters() if q_.requires_grad], lr=a.lr)


def parse(s):
    m = re.search(r"-?\d+", s)
    return int(m.group()) if m else None


@torch.no_grad()
def generate(prompts, greedy):
    model.eval()
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=a.tau, top_k=0, top_p=1.0)
    out = model.generate(**enc, max_new_tokens=5, pad_token_id=tok.pad_token_id, **kw)
    model.train()
    return [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True) for o in out]


def seq_logprob(prompts, answers):
    """Sum log-prob of answer tokens (answer text = ' <int>\\n' + eos)."""
    full = [p_ + ans for p_, ans in zip(prompts, answers)]
    tok.padding_side = "right"
    enc = tok(full, return_tensors="pt", padding=True).to(dev)
    tok.padding_side = "left"
    plen = [len(tok(p_).input_ids) for p_ in prompts]
    logits = model(**enc).logits[:, :-1].float()
    tgt = enc.input_ids[:, 1:]
    lp = torch.log_softmax(logits, -1).gather(2, tgt[..., None])[..., 0]
    mask = torch.zeros_like(lp)
    for i, n in enumerate(plen):
        L = int(enc.attention_mask[i].sum())
        mask[i, n - 1: L - 1] = 1
    return (lp * mask).sum(1)


def achieved(x, y, v):
    if v is None:
        return -1
    js = [j for j, o in enumerate(OPS) if o(x, y) == v]
    return random.choice(js) if js else -1


@torch.no_grad()
def evaluate():
    P = [problem() for _ in range(a.eval_n)]
    tgt = [OPS[g](x, y) for x, y, g in P]
    def acc(hgoals):
        ans = []
        for i in range(0, len(P), 256):
            ans += generate([prompt(x, y, teacher(hg)) for (x, y, _), hg in zip(P[i:i + 256], hgoals[i:i + 256])], True)
        return [parse(s) for s in ans]
    out = {}
    at = acc([g for _, _, g in P])
    out["acc_true"] = sum(v == t for v, t in zip(at, tgt)) / len(P)
    shuf = [g for _, _, g in P]
    random.shuffle(shuf)
    as_ = acc(shuf)
    out["acc_shuf"] = sum(v == t for v, t in zip(as_, tgt)) / len(P)
    out["hint_use"] = out["acc_true"] - out["acc_shuf"]
    js = [(g + random.randint(1, K - 1)) % K for _, _, g in P]
    ac = acc(js)
    out["cf_follow"] = sum(v == OPS[j](x, y) for v, j, (x, y, _) in zip(ac, js, P)) / len(P)
    out["cf_stay"] = sum(v == t for v, t in zip(ac, tgt)) / len(P)
    out["answer_is_op"] = [sum(v == OPS[k](x, y) for v, (x, y, _) in zip(as_, P)) / len(P) for k in range(K)]
    return out


buf = []
log = []
t0 = time.time()
for it in range(a.iters + 1):
    if it % a.eval_every == 0:
        training_rng = random.getstate()
        random.seed(1000000 + a.seed)
        e = evaluate()
        random.setstate(training_rng)
        e.update(iter=it, rollouts=it * a.collect, time=time.time() - t0)
        log.append(e)
        print(f"[lm {a.hints} {a.rule} rho={a.rho} s={a.seed}] it {it} acc {e['acc_true']:.3f} shuf {e['acc_shuf']:.3f} "
              f"use {e['hint_use']:.3f} follow {e['cf_follow']:.3f} stay {e['cf_stay']:.3f} "
              f"ops {['%.2f' % v for v in e['answer_is_op']]} t {e['time']:.0f}s", flush=True)
    if it == a.iters:
        break
    P = [problem() for _ in range(a.collect)]
    H = [teacher(g) for _, _, g in P]
    outs = generate([prompt(x, y, h) for (x, y, _), h in zip(P, H)], greedy=False)
    for (x, y, g), h, s in zip(P, H, outs):
        v = parse(s)
        buf.append((x, y, g, h, v, float(v == OPS[g](x, y)), achieved(x, y, v)))
    buf = buf[-a.buffer:]
    for _ in range(a.updates):
        batch = random.sample(buf, min(a.batch, len(buf)))
        prompts, answers, w = [], [], []
        for x, y, g, h, v, r, z in batch:
            relabeled = a.rule != "none" and z >= 0 and random.random() < a.rho
            if relabeled:
                r = 1.0
                if a.rule == "tchr":
                    h = teacher(z)
            if a.rule == "canon" or (a.rule == "canon_rel" and relabeled):
                goal = z if relabeled else g
                h = NATURAL[goal] if a.hints == "natural" else f"Hint: {CODE[perm[goal]]} {FILL[0]}."
            prompts.append(prompt(x, y, h))
            answers.append(f" {v}\n" if v is not None else " ?\n")
            w.append(r)
        w = torch.tensor(w, device=dev)
        if w.sum() == 0:
            continue
        loss = -(w * seq_logprob(prompts, answers)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

if a.out:
    json.dump({"args": vars(a), "log": log, "final": log[-1]}, open(a.out, "w"))
