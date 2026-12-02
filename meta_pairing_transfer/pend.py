"""Learn between two fixed-marginal torque pairings on fresh replay banks."""
import json
import torch
from torch import nn
from pendulum_stationary import bank, actor_contribution, PHASES, physical_return

def examples(seed):
    columns=bank(seed,16)
    g=[actor_contribution(col,t,True) for col,t in zip(columns,PHASES)]
    scale=max(v.abs().max() for v in g)
    a,b=[v.sort().values/scale for v in g]
    moves=.15*torch.stack((torch.stack((a,b),1),torch.stack((a,b.flip(0)),1)))
    probes=.15*torch.tensor([[1.,1.],[-1.,-1.],[1.,-1.],[-1.,1.]])
    values=[]; contrasts=[]
    for reset in ("hanging","upright"):
        ret=physical_return(moves,reset).mean(-1)-physical_return(torch.zeros(2),reset)
        q=physical_return(probes,reset)
        contrasts.append(100*(q[:2].mean()-q[2:].mean()))
        values.append(100*ret)
    return torch.stack(contrasts),torch.stack(values)

def study(seed):
    feats=[]; gains=[]
    for i in range(48):
        f,y=examples(490000+100*seed+i)
        mix=torch.arange(8)/7 if i<24 else (torch.arange(7)+.5)/7
        feats.append((mix*f[0]+(1-mix)*f[1])[:,None])
        gains.append(mix[:,None]*y[0]+(1-mix[:,None])*y[1])
    torch.manual_seed(seed+200)
    model=nn.Sequential(nn.Linear(1,8),nn.Tanh(),nn.Linear(8,2))
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    x,y=torch.cat(feats[:24]),torch.cat(gains[:24])
    for _ in range(160):
        loss=-(model(x).softmax(1)*y).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
    x,y=torch.cat(feats[24:]),torch.cat(gains[24:])
    def score(k):return y.gather(1,k[:,None]).mean().item()
    return dict(seed=seed,learned=score(model(x).argmax(1)),curvature=score((x[:,0]<0).long()),oracle=y.max(1).values.mean().item(),fixed=y.mean(0).max().item(),random=y.mean().item(),shuffled=score(model(x[torch.randperm(len(x))]).argmax(1)))
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    for s in range(12):print(json.dumps(study(s)),flush=True)
