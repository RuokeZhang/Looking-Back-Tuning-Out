"""Matched offline TD3+BC training with fixed replay marginals and batch size."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from learned_critic_groups import TD3, collect, sample, rollouts
from control_tasks import Task

def experiment(name, seed, batch, steps, ordinary_only=False, success_only=False):
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed + 1)
    task = Task(name, True)
    log = collect(task,384)
    if success_only:
        states,actions,assigned = log
        episodes = torch.arange(len(assigned),device="cuda")[:,None]
        tagged = (states,actions,torch.cat((assigned,episodes),dim=1))
        state,action,nxt,tagged_goal,her,left = sample(task,tagged,32768,rng)
        ep = tagged_goal[:,-1].long()
        ordinary = tagged_goal[:,:-1]
        episode_hit = task.success(states[:,1:],assigned[:,None,:]).any(dim=1).flatten()
    else:
        state,action,nxt,ordinary,her,left = sample(task,log,32768,rng)
    goal = torch.where(torch.rand(len(state),1,device="cuda",generator=rng)<.8,her,ordinary)
    if ordinary_only:
        goal = ordinary
    rows = (state,action,nxt,goal,goal,left)
    hit = task.success(nxt,goal).flatten().long()
    key = hit
    for dim in range(action.shape[1]):
        key = 8*key + ((action[:,dim]+1)*4).long().clamp(0,7)
    order = key.argsort(stable=True)
    models={}
    methods = ("ordinary",) if ordinary_only else ("iid","unsorted","stratified")
    retained = {}
    if success_only:
        retained = {"hit_only":hit.nonzero().flatten(),
                    "successful_episodes":episode_hit[ep].nonzero().flatten()}
        methods = tuple(retained)
        if any(len(ids)==0 for ids in retained.values()):
            raise ValueError(f"Empty success pool for {name}, seed {seed}")
    for method in methods:
        torch.manual_seed(seed+2)
        model=TD3(task.observation(state[:1],goal[:1],left[:1]).shape[-1],task.ad)
        models[method]=(model,torch.Generator(device="cuda").manual_seed(seed+3))
    size=len(goal)
    slot=torch.arange(batch,device="cuda")
    for step in range(1,steps+1):
        raw=torch.rand(batch,generator=rng,device="cuda")
        perm=slot[torch.randperm(batch,device="cuda",generator=rng)]
        strat=((perm+raw)*size/batch).long()
        independent=(raw*size).long()
        ids={"ordinary":independent,"iid":independent,"unsorted":strat,"stratified":order[strat]}
        for method,pool in retained.items():
            ids[method] = pool[(raw*len(pool)).long()]
        for method,(model,noise) in models.items():
            model.step(task,tuple(x[ids[method]] for x in rows),step,noise)
        if step in (steps//2,steps):
            means={}
            for method,(model,_) in models.items():
                layer=model.actor[-1]
                head=torch.cat((layer.weight,layer.bias[:,None]),1).detach()
                means[method]=rollouts(task,model.actor,head[None],2048,seed+4)[0].mean().item()*100
            print(json.dumps(dict(task=name,seed=seed,batch=batch,step=step,means=means,**({"retained_rows":{k:len(v) for k,v in retained.items()}} if success_only else {}))),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=12)
    p.add_argument("--first-seed",type=int,default=508091)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--steps",type=int,default=1024)
    p.add_argument("--ordinary-only",action="store_true")
    p.add_argument("--success-only",action="store_true")
    args=p.parse_args()
    if args.ordinary_only and args.success_only:
        p.error("Choose one comparator mode")
    assert torch.cuda.is_available()
    for j in range(args.seeds):
        for task in ("gate","arm","car"):
            experiment(task,args.first_seed+19*j,args.batch,args.steps,args.ordinary_only,args.success_only)
