"""CUDA-only TD3+BC replay-group assay on continuous arm and gated navigation."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from control_tasks import Task

SIZES = (1, 2, 3, 4, 6, 8)
GAMMA = .98


def mlp(nin, nout):
    return nn.Sequential(nn.Linear(nin, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, nout))


@torch.no_grad()
def collect(task, episodes):
    state = task.start((episodes,))
    goal = task.goals(state)
    mixing = torch.rand(episodes, 1, device='cuda')
    exploration = torch.zeros(episodes, task.ad, device='cuda')
    states, actions = [state], []
    for _ in range(task.h):
        exploration = .78 * exploration + .60 * torch.randn_like(exploration)
        a = (mixing * task.behavior(state, goal) + (1.10 - .70 * mixing) * exploration).clamp(-1, 1)
        state = task.step(state, a, torch.randn_like(a))
        states.append(state)
        actions.append(a)
    return torch.stack(states, 1), torch.stack(actions, 1), goal


def sample(task, log, size, rng):
    states, actions, goals = log
    ep = torch.randint(len(goals), (size,), generator=rng, device='cuda')
    step = torch.randint(task.h, (size,), generator=rng, device='cuda')
    future = step + 1 + (torch.rand(size, generator=rng, device='cuda') * (task.h-step)).long()
    ordinary = goals[ep]
    hindsight = task.achieved(states[ep, future])
    left = ((task.h-step) / task.h).unsqueeze(-1)
    return states[ep, step], actions[ep, step], states[ep, step+1], ordinary, hindsight, left


class TD3:
    def __init__(self, obs, commands):
        self.actor = mlp(obs, commands).cuda()
        self.q1, self.q2 = mlp(obs+commands, 1).cuda(), mlp(obs+commands, 1).cuda()
        self.target = [copy.deepcopy(m).requires_grad_(False) for m in (self.actor, self.q1, self.q2)]
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=.0006, fused=True)
        self.critic_opt = torch.optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=.0006, fused=True)

    def step(self, task, rows, iteration, rng):
        s, a, nxt, original, hindsight, left = rows
        relabel = torch.rand(original.shape[:-1]+(1,), generator=rng, device='cuda') < .8
        g = torch.where(relabel, hindsight, original)
        x = task.observation(s, g, left)
        y = task.observation(nxt, g, left-1/task.h)
        al, q1, q2 = self.target
        with torch.no_grad():
            hit = task.success(nxt, g)
            epsilon = .2 * torch.randn(a.shape, generator=rng, device='cuda')
            cmd = (al(y).tanh()+epsilon.clamp(-.5,.5)).clamp(-1,1)
            yy = torch.cat((y, cmd), -1)
            target = hit.float()-1 + GAMMA*torch.minimum(q1(yy),q2(yy))*(~hit)*(left>1.5/task.h)
        xa = torch.cat((x,a), -1)
        loss = (self.q1(xa)-target).square().mean() + (self.q2(xa)-target).square().mean()
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        if iteration % 2 == 0:
            cmd = self.actor(x).tanh()
            q = self.q1(torch.cat((x,cmd),-1))
            aloss = (cmd-a).square().mean()-2.5*q.mean()/q.detach().abs().mean().clamp_min(.001)
            self.actor_opt.zero_grad(set_to_none=True)
            aloss.backward()
            self.actor_opt.step()
            with torch.no_grad():
                for dst, src in zip(self.target, (self.actor, self.q1, self.q2)):
                    for p, w in zip(dst.parameters(), src.parameters()):
                        p.lerp_(w, .005)


def replay_directions(task, model, rows, goal, qscale):
    # Exact per-example gradient of the TD3+BC actor objective restricted to its
    # final linear layer. The full policy and twin critic were trained by TD3.
    s, action, _, _, _, left = rows
    x = task.observation(s, goal, left)
    with torch.no_grad():
        features = model.actor[:-1](x)
        latent = torch.cat((features, torch.ones_like(features[:, :1])), -1)
        raw = model.actor[-1](features)
    raw.requires_grad_(True)
    cmd = raw.tanh()
    q = model.q1(torch.cat((x, cmd),-1))
    obj = 2.5*q.squeeze(-1)/qscale - (cmd-action).square().mean(-1)
    g, = torch.autograd.grad(obj.sum(), raw)
    return g.unsqueeze(-1)*latent.unsqueeze(1)


def command(actor, observation, heads):
    f = actor[:-1](observation)
    f = torch.cat((f, torch.ones_like(f[..., :1])), -1)
    return torch.bmm(f, heads.transpose(1,2)).tanh()


@torch.no_grad()
def curvature_score(task, model, base, delta, probe):
    states, _, _, goals, _, left = probe
    x = task.observation(states,goals,left)
    x = x.unsqueeze(0).expand(len(delta),-1,-1)
    plus = command(model.actor, x, base+delta)
    minus = command(model.actor, x, base-delta)
    incumbent = model.actor(x[0]).tanh()
    q0 = model.q1(torch.cat((x[0],incumbent),-1)).mean()
    return (model.q1(torch.cat((x,plus),-1)) +
            model.q1(torch.cat((x,minus),-1))).mean((1,2)) - 2*q0


@torch.no_grad()
def rollouts(task, actor, heads, batch_size, seed):
    # Fresh paired rollouts share goals, initial states and physical disturbances
    # over all candidate policies; the selection proxy never sees these outcomes.
    torch.manual_seed(seed)
    s0 = task.start((batch_size,))
    goals = task.goals(s0)
    noise = torch.randn(task.h,batch_size,task.ad,device='cuda')
    all_scores = []
    for block in heads.split(32):
        g = goals[None].expand(len(block),-1,-1)
        s = s0[None].expand(len(block),-1,-1)
        score = torch.zeros_like(g[...,0])
        hit = torch.zeros_like(score,dtype=torch.bool)
        for j in range(task.h):
            x = task.observation(s,g,torch.full_like(g[...,:1],(task.h-j)/task.h))
            s = task.step(s,command(actor,x,block),noise[j])
            new = task.success(s,g).squeeze(-1) & ~hit
            score += new * GAMMA**j
            hit |= new
        all_scores.append(score)
    return torch.cat(all_scores)


def measure(task, model, log, probe_log, cfg, rng, seed):
    replay = sample(task,log,cfg.pool,rng)
    probe = sample(task,probe_log,cfg.probe_rows,rng)
    x = task.observation(replay[0],replay[4],replay[5])
    with torch.no_grad():
        qscale = model.q1(torch.cat((x,model.actor(x).tanh()),-1)).abs().mean().clamp_min(.001)
        layer = model.actor[-1]
        base = torch.cat((layer.weight, layer.bias[:,None]),-1)
    her = replay_directions(task,model,replay,replay[4],qscale)
    ordinary = replay_directions(task,model,replay,replay[3],qscale)
    median = her.flatten(1).norm(dim=1).median().clamp_min(1e-8)
    step = cfg.radius / median
    heads = [base[None]]
    assignments = {}
    search_start = time.perf_counter()
    for k in SIZES:
        # Every candidate partition contains every original row exactly once.
        # A fresh uniform slot permutation preserves each slot's marginal.
        groups_per_partition = cfg.pool//k
        partitions = torch.rand(cfg.partitions,cfg.pool,generator=rng,device='cuda').argsort(dim=-1)
        grouped = partitions.view(cfg.partitions,groups_per_partition,k)
        proposed = step*her[grouped].mean(dim=2)
        score = curvature_score(task,model,base,proposed.flatten(0,1),probe)
        chosen = score.view(cfg.partitions,-1).mean(dim=1).argmax().item() if k != 1 else 0
        index = torch.randint(cfg.pool,(groups_per_partition,k),generator=rng,device='cuda')
        draws = {
            'ordinary': step*ordinary[grouped[0]].mean(dim=1),
            'independent': step*her[index].mean(dim=1),
            'random_partition': proposed[0],
            'curvature': proposed[chosen],
        }
        assert torch.allclose(draws['random_partition'].mean(0),
                              draws['curvature'].mean(0),atol=2e-8)
        methods = {}
        for name,moves in draws.items():
            start = sum(len(h) for h in heads)
            heads.append(base+moves)
            methods[name] = (slice(start,start+len(moves)),moves.flatten(1).norm(dim=1).mean().item())
        assignments[k] = (methods,chosen)
    torch.cuda.synchronize()
    score_seconds = time.perf_counter()-search_start
    audit_start = time.perf_counter()
    y = rollouts(task,model.actor,torch.cat(heads),cfg.audit_episodes,seed)
    torch.cuda.synchronize()
    audit_seconds = time.perf_counter()-audit_start
    data = {}
    for k,(methods,index) in assignments.items():
        original = y[methods['ordinary'][0]].mean(0)
        checkpoint = {}
        for method,(ids,norm) in methods.items():
            v = y[ids]
            against_stay = (v-y[0]).mean(1)
            against_ord = (v-original).mean(1)
            gain = (v.mean(0)-original)
            delta = (v.mean(0)-y[0])
            cfg_margin = cfg.margin
            stderr = lambda x: x.std(unbiased=True).item() / len(x)**.5
            checkpoint[method] = dict(gain_over_staying=delta.mean().item(),
                                      gain_over_ordinary=gain.mean().item(),
                                      se_staying=stderr(delta),se_ordinary=stderr(gain),
                                      good_fraction=((against_stay>cfg_margin) &
                                                     (against_ord>cfg_margin)).float().mean().item(),
                                      groups=len(v),mean_update_norm=norm)
        paired = y[methods['curvature'][0]].mean(0)
        n = len(paired)
        log_term = math.log(4*len(SIZES)/.05)
        def lower(values):
            penalty = math.sqrt(2*values.var(unbiased=True).item()*log_term/n)
            return values.mean().item()-penalty-14*log_term/(3*(n-1))
        lower_stay = lower(paired-y[0])
        lower_ordinary = lower(paired-original)
        data[k] = dict(chosen_partition=index,methods=checkpoint,
                       lower_staying=lower_stay,lower_ordinary=lower_ordinary,
                       passes_audit=min(lower_stay,lower_ordinary)>0)
    return dict(incumbent=y[0].mean().item(),score_seconds=score_seconds,
                audit_episodes=cfg.audit_episodes,audit_seconds=audit_seconds,by_size=data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', nargs='+', default=['arm','gate'], choices=['arm','gate','car'])
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--checkpoints', type=int, nargs='+', default=[4000,16000])
    p.add_argument('--episodes', type=int, default=384)
    p.add_argument('--batch', type=int, default=96)
    p.add_argument('--audit-episodes', type=int, default=1024)
    p.add_argument('--probe-rows', type=int, default=64)
    p.add_argument('--partitions', type=int, default=24)
    p.add_argument('--pool', type=int, default=24)
    p.add_argument('--radius', type=float, default=.02)
    p.add_argument('--margin', type=float, default=.005)
    cfg = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires a CUDA GPU.')
    if cfg.pool<=0 or any(cfg.pool % k for k in SIZES):
        p.error('--pool must be a positive multiple of 24')
    if cfg.audit_episodes<2 or cfg.partitions<2 or not all(i>0 for i in cfg.checkpoints):
        p.error('Use at least two audit episodes and two partitions, and positive checkpoint indices.')
    result = dict(config={**vars(cfg),'out':str(cfg.out)},records=[],device=torch.cuda.get_device_name(),
                  version=torch.__version__)
    rng = torch.Generator(device='cuda')
    for name in cfg.tasks:
        task_index = ('arm','gate','car').index(name)
        task = Task(name,True)
        for seed in range(cfg.seed_start,cfg.seed_start+cfg.seeds):
            key = 319824 + 1693*seed + 2000311*task_index
            torch.manual_seed(key)
            rng.manual_seed(key+5)
            training = collect(task,cfg.episodes)
            probe = collect(task,48)
            states,_,goals = training
            obs = task.observation(states[:,0],goals,torch.ones_like(goals[:,:1])).shape[-1]
            model = TD3(obs, task.ad)
            for iteration in range(1,max(cfg.checkpoints)+1):
                model.step(task,sample(task,training,cfg.batch,rng),iteration,rng)
                if iteration in cfg.checkpoints:
                    values = measure(task,model,training,probe,cfg,rng,key+100000003+iteration)
                    result['records'].append(dict(task=name,seed=seed,iteration=iteration,**values))
                    cfg.out.parent.mkdir(parents=True,exist_ok=True)
                    staged = cfg.out.with_suffix('.partial')
                    staged.write_text(json.dumps(result,indent=2))
                    staged.replace(cfg.out)
                    print(name,seed,iteration,'audited',flush=True)


if __name__ == '__main__':
    main()
