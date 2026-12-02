"""One 256-slot Adam actor step at ordinary noisy-control checkpoints."""
import json,sys
import torch
from learned_critic_groups import TD3,collect,sample,replay_directions,command,rollouts
from control_tasks import Task

def study(name,seed):
    key=921441+seed+1000*(name=='gate')
    torch.manual_seed(key);rng=torch.Generator(device='cuda').manual_seed(key+2)
    task=Task(name,True);log=collect(task,384);probe_log=collect(task,64)
    states,_,goals=log
    model=TD3(task.observation(states[:,0],goals,torch.ones_like(goals[:,:1])).shape[-1],task.ad)
    for t in range(1,1537):model.step(task,sample(task,log,96,rng),t,rng)
    rows=sample(task,log,16,rng);probe=sample(task,probe_log,128,rng)
    obs=task.observation(rows[0],rows[4],rows[5])
    scale=model.q1(torch.cat((obs,model.actor(obs).tanh()),-1)).abs().mean().detach().clamp_min(.001)
    h=replay_directions(task,model,rows,rows[4],scale);o=replay_directions(task,model,rows,rows[3],scale)
    layer=model.actor[-1];pars=(layer.weight,layer.bias);opt=model.actor_opt
    def joined(items):return torch.cat((items[0],items[1][:,None]),1)
    head=joined(pars).detach()
    m=-joined([opt.state[p]['exp_avg'] for p in pars])
    v=joined([opt.state[p]['exp_avg_sq'] for p in pars])
    t=int(opt.state[pars[0]]['step'].item())+1
    def update(raw):return .0006*(.9*m+.1*raw)/(1-.9**t)/(((.999*v+.001*raw.square())/(1-.999**t)).sqrt()+1e-8)
    a,b=h[rows[4][:,0].argsort()].reshape(2,8,*h.shape[1:]).mean(1)
    f=torch.arange(33,device='cuda')[:,None,None]/32
    raw=(1-f)*a+f*b
    samples=torch.randint(16,(12,256),device='cuda',generator=rng)
    mixed=torch.where(torch.rand((12,256,1,1),device='cuda',generator=rng)<.8,h[samples],o[samples])
    heads=head+update(torch.cat((raw,o.mean(0)[None],h[samples].mean(1),mixed.mean(1))))
    px=task.observation(probe[0],probe[3],probe[5]).expand(len(raw),-1,-1)
    with torch.no_grad():
        q=model.q1(torch.cat((px,command(model.actor,px,heads[:33])),-1)).mean((1,2))
        y=rollouts(task,model.actor,torch.cat((heads,head[None])),4096,key+300000).mean(1)
        y=100*(y-y[-1])
    data=dict(task=name,seed=seed,ordinary=y[33].item(),iid=y[34:46].mean().item(),mixed=y[46:58].mean().item(),
              shared=y[[0,32]].mean().item(),balanced=y[16].item(),grid={})
    for n in (2,4,8,16,32):
        i,j=torch.meshgrid(torch.arange(n//2+1,device='cuda'),torch.arange(n//2,n+1,device='cuda'),indexing='ij')
        p=(j-n/2)/(j-i).clamp_min(1)
        i,j=i*(32//n),j*(32//n)
        val=p*y[i]+(1-p)*y[j];score=p*q[i]+(1-p)*q[j]
        data['grid'][n]=dict(selected=val.flatten()[score.argmax()].item(),empirical_ceiling=val.max().item())
    return data
if __name__=='__main__':
    assert torch.cuda.is_available()
    for name in ('arm','gate'):
        for s in range(12):print(json.dumps(study(name,s)),flush=True)
