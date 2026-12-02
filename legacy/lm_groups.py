"""CUDA SmolLM2-135M last-digit task with a trained output adapter and hindsight goals."""
import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from learned_critic_groups import SIZES

MODEL = 'HuggingFaceTB/SmolLM2-135M'
REQUESTS = (
    'Return the last digit of the sum',
    'Return an even digit', 'Return an odd digit',
    *tuple(f'Return a digit whose remainder modulo five is {i}' for i in range(5)),
)


def episode_log():
    pairs = list(combinations_with_replacement(range(10,100),2))
    random.Random(63083).shuffle(pairs)
    return pairs[:640], pairs[640:896], pairs[896:1408]


@torch.no_grad()
def encode(model, tok, pairs, digit_ids, projection, goals, task):
    if task == 'sum':
        prompts = [f'Numbers: {a} and {b}. Task: {goal}. Digit:'
                   for goal in goals for a,b in pairs]
        labels = [(a+b)%10 for a,b in pairs]
    else:
        requests = ('Copy the marked digit', *goals[1:])
        prompts = [f'Card {a} / {b}. Task: {goal}. Marked digit: {a%10}. Digit:'
                   for goal in requests for a,b in pairs]
        labels = [a%10 for a,b in pairs]
    logits, features = [], []
    output = model.get_output_embeddings().weight[digit_ids]
    for offset in range(0,len(prompts),64):
        inputs = tok(prompts[offset:offset+64],padding=True,return_tensors='pt').to('cuda')
        last = model.model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
        logits.append(last @ output.float().T)
        features.append(F.normalize(last @ projection,dim=-1)*projection.shape[1]**.5)
    target = torch.tensor(labels,device='cuda')
    return (torch.cat(logits).view(len(goals),len(pairs),10),
            torch.cat(features).view(len(goals),len(pairs),-1),target)


def direction(head, features, old_logits, token, reward):
    probability = (old_logits+features @ head.T).softmax(-1)
    delta = (F.one_hot(token,10)-probability)*reward[:,None]
    return delta.unsqueeze(-1)*features.unsqueeze(1)


@torch.no_grad()
def success(heads, encoded):
    old, x, y = encoded
    scores = (torch.einsum('bcd,nd->bnc',heads,x[0])+old[0]).softmax(-1)
    exact = scores.gather(-1,y[None,:,None].expand(len(heads),-1,1)).squeeze(-1)
    greedy = scores.argmax(-1)==y
    return exact,greedy.float()


@torch.no_grad()
def assay(head, train, proxy, test, cfg, rng):
    old, x, answers = train
    index = torch.randperm(len(answers),device='cuda',generator=rng)[:24]
    prob = (old[0,index]+x[0,index] @ head.T).softmax(-1)
    logged = prob.multinomial(1,generator=rng).squeeze(-1)
    actual = answers[index]
    # Original-task on-policy score with exact per-context reward baseline.
    baseline = prob.gather(1,actual[:,None]).squeeze(-1)
    orig = direction(head,x[0,index],old[0,index],logged,(logged==actual).float()-baseline)
    # Each logged digit satisfies its observed parity and residue. Pick one
    # property independently of which policy would later pass the original task.
    parity = 1+logged%2
    residue = 3+logged%5
    choose = torch.rand(len(index),device='cuda',generator=rng)<.5
    g = torch.where(choose,parity,residue)
    aux = direction(head,x[g,index],old[g,index],logged,torch.ones_like(baseline))
    step = cfg.radius / aux.flatten(1).norm(dim=-1).median().clamp_min(1e-8)
    baseline_test, greedy0 = success(head[None],test)
    data = {}
    for k in SIZES:
        pool = len(index)
        paths = torch.rand(cfg.partitions,pool,device='cuda',generator=rng).argsort(-1)
        paths = paths.reshape(cfg.partitions,pool//k,k)
        candidates = step*aux[paths].mean(2)
        moves = candidates.flatten(0,1)
        plus = success(head+moves,proxy)[0].mean(1)
        minus = success(head-moves,proxy)[0].mean(1)
        selected = ((plus+minus).reshape(cfg.partitions,-1).mean(1).argmax().item()
                    if k>1 else 0)
        iid = torch.randint(pool,(pool//k,k),device='cuda',generator=rng)
        choices = dict(ordinary=step*orig[paths[0]].mean(1),independent=step*aux[iid].mean(1),
                       random_partition=candidates[0],curvature=candidates[selected])
        assert torch.allclose(choices['random_partition'].mean(0),choices['curvature'].mean(0),atol=2e-8)
        tests = {key:success(head+ds,test) for key,ds in choices.items()}
        ordinary = tests['ordinary'][0].mean(0)
        record = {}
        for name,(v,greedy) in tests.items():
            vs_stay, vs_ord = v-baseline_test, v-ordinary
            record[name] = dict(good_fraction=((vs_stay.mean(1)>cfg.margin)&
                                               (vs_ord.mean(1)>cfg.margin)).float().mean().item(),
                                gain_over_staying=vs_stay.mean().item(),
                                gain_over_ordinary=vs_ord.mean().item(),
                                greedy_gain_over_staying=(greedy-greedy0).mean().item(),
                                groups=len(v))
        data[k] = dict(methods=record,chosen_partition=selected)
    return dict(incumbent=baseline_test.mean().item(),by_size=data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seeds',type=int,default=8)
    ap.add_argument('--model',default=MODEL)
    ap.add_argument('--task',choices=('sum','copy'),default='sum')
    ap.add_argument('--revision',default='main')
    ap.add_argument('--train-steps',type=int,default=120)
    ap.add_argument('--partitions',type=int,default=24)
    ap.add_argument('--radius',type=float,default=.02)
    ap.add_argument('--margin',type=float,default=.005)
    cfg = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required.')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model,revision=cfg.revision,padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Turing (SM 7.5) supports FP16. Use native BF16 on Ampere or newer.
    backbone_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(cfg.model,revision=cfg.revision,
                                              torch_dtype=backbone_dtype).to('cuda').eval()
    model.requires_grad_(False)
    digits = [tok.encode(str(x),add_special_tokens=False) for x in range(10)]
    assert all(len(x)==1 for x in digits) and len({x[0] for x in digits})==10
    digit_ids = torch.tensor([x[0] for x in digits],device='cuda')
    rng = torch.Generator(device='cuda').manual_seed(834263)
    projection = torch.linalg.qr(torch.randn(model.config.hidden_size,32,device='cuda',generator=rng))[0]
    a,b,c = episode_log()
    train = encode(model,tok,a,digit_ids,projection,REQUESTS,cfg.task)
    proxy = encode(model,tok,b,digit_ids,projection,REQUESTS[:1],cfg.task)
    test = encode(model,tok,c,digit_ids,projection,REQUESTS[:1],cfg.task)
    result = dict(model=cfg.model,revision=getattr(model.config,'_commit_hash',None),
                  backbone_dtype=str(backbone_dtype),torch_version=torch.__version__,
                  config={**vars(cfg),'out':str(cfg.out)},records=[],device=torch.cuda.get_device_name())
    old,x,target = train
    zero = torch.zeros(1,10,32,device='cuda')
    base_prob,base_greedy = success(zero,test)
    result['base_heldout_expected'] = base_prob.mean().item()
    result['base_heldout_greedy'] = base_greedy.mean().item()
    for seed in range(cfg.seeds):
        rng.manual_seed(814197+1693*seed)
        head = torch.zeros(10,32,device='cuda',requires_grad=True)
        opt = torch.optim.Adam([head],lr=.015)
        for _ in range(cfg.train_steps):
            ids = torch.randint(len(target),(64,),device='cuda',generator=rng)
            loss = F.cross_entropy(old[0,ids]+x[0,ids] @ head.T,target[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        values = assay(head.detach(),train,proxy,test,cfg,rng)
        if cfg.task == 'copy':
            values['incumbent_greedy'] = success(head.detach()[None],test)[1].mean().item()
        result['records'].append(dict(task='SmolLM2-135M' if cfg.task == 'sum' else 'SmolLM2 copy',
                                      seed=seed,iteration=cfg.train_steps,**values))
        cfg.out.parent.mkdir(parents=True,exist_ok=True)
        staged = cfg.out.with_suffix('.partial')
        staged.write_text(json.dumps(result,indent=2))
        staged.replace(cfg.out)
        print('LM seed',seed,'audited',flush=True)


if __name__ == '__main__':
    main()
