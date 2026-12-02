"""Audit exact conditional batch variance for an additive final-layer actor gradient."""
from stratified import Task, TD3, collect, sample, torch
from learned_critic_groups import replay_directions
import json

def audit(task_name, seed):
    torch.manual_seed(seed)
    rng=torch.Generator(device="cuda").manual_seed(seed+1)
    task=Task(task_name,True)
    log=collect(task,384)
    rows=sample(task,log,32768,rng)
    state,act,nxt,goal,her,left=rows
    goal=torch.where(torch.rand(len(goal),1,device="cuda",generator=rng)<.8,her,goal)
    rows=(state,act,nxt,goal,goal,left)
    obs=task.observation(state,goal,left)
    torch.manual_seed(seed+2)
    model=TD3(obs.shape[1],task.ad)
    key=task.success(nxt,goal).flatten().long()
    for dim in range(act.shape[1]):
        key=8*key+((act[:,dim]+1)*4).long().clamp(0,7)
    for t in range(1,1025):
        ids=torch.randint(len(goal),(64,),device="cuda",generator=rng)
        model.step(task,tuple(x[ids] for x in rows),t,rng)
    with torch.no_grad():
        scale=model.q1(torch.cat((obs,model.actor(obs).tanh()),1)).abs().mean().clamp_min(.001)
    grad=replay_directions(task,model,rows,goal,scale).flatten(1).double()
    total=grad.var(dim=0,correction=0).sum()
    ratios={}
    for label,order in (("unsorted",torch.arange(len(key),device="cuda")),("stratified",key.argsort(stable=True))):
        means=grad[order].reshape(64,-1,grad.shape[-1]).mean(1)
        ratios[label]=float(means.var(dim=0,correction=0).sum()/total)
    curve={}
    sorted_grad=grad[key.argsort(stable=True)]
    for batch in (8,16,32,64,128):
        means=sorted_grad.reshape(batch,-1,grad.shape[-1]).mean(1)
        remaining=1-means.var(dim=0,correction=0).sum()/total
        curve[batch]=float(batch/remaining)
    # TD3+BC uses a random normalization. Include it and the inherited Adam state.
    with torch.no_grad():
        qabs=model.q1(torch.cat((obs,model.actor(obs).tanh()),1)).abs().flatten().double()
    bc=replay_directions(task,model,rows,goal,1e20).flatten(1).double()
    reward=(grad-bc)*scale
    layer=model.actor[-1]
    def state_vector(name):
        a=model.actor_opt.state[layer.weight][name]
        b=model.actor_opt.state[layer.bias][name]
        return torch.cat((a,b[:,None]),dim=1).flatten().double()
    mom=-state_vector("exp_avg")
    second=state_vector("exp_avg_sq")
    t=1+int(model.actor_opt.state[layer.weight]["step"].item())
    def adam(g):
        return .0006*(.9*mom+.1*g)/(1-.9**t)/(((.999*second+.001*g.square())/(1-.999**t)).sqrt()+1e-8)
    truth=adam(grad.mean(0))
    errors={}
    order=key.argsort(stable=True)
    for batch in (32,64):
        aggregate=torch.zeros(2,device="cuda",dtype=torch.float64)
        for _ in range(32):
            u=torch.rand(128,batch,device="cuda",generator=rng)
            ids=(len(goal)*u).long()
            ids_strat=order[((torch.arange(batch,device="cuda")+u)*len(goal)/batch).long()]
            for i,ix in enumerate((ids,ids_strat)):
                estimate=bc[ix].mean(1)+reward[ix].mean(1)/qabs[ix].mean(1,keepdim=True).clamp_min(.001)
                aggregate[i]+=(adam(estimate)-truth).square().sum(1).mean()
        errors[batch]=(aggregate/32).tolist()
    print(json.dumps(dict(task=task_name,seed=seed,variance_fraction_removed=ratios,
                          equivalent_iid_batch=curve,adam_mse=errors)),flush=True)

if __name__=="__main__":
    assert torch.cuda.is_available()
    for j in range(6):
        for task_name in ("gate","arm","car"):
            audit(task_name,904501+j*17)
