"""Exact binomial averages and a matched-query simulator control. CUDA only."""
import json, math
import torch
from docking import critic,G,directions

def gradient(x,g):
    x=x.detach().requires_grad_()
    return torch.autograd.grad(critic(x+g/2,g,1.4).sum(),x)[0].detach()
def reward(x):
    return critic(x,torch.zeros(2),1.4)
def audit(x,m,v,t):
    g=torch.tensor(G)
    h=gradient(x.expand(4,2),g)
    scale=directions(1.4)[1]
    a,b=h[:2].mean(0),h[2:].mean(0)
    original=gradient(x,torch.zeros(2))
    out=[]
    for count in (1,8,64,128):
        k=torch.arange(count+1)
        weights=torch.tensor([math.comb(count,i)/2**count for i in range(count+1)])
        draws=(k[:,None]*a+(count-k[:,None])*b)/count
        for opt in ('SGD','Adam'):
            def apply(d):
                if opt=='SGD': return .8*d/scale
                mm=(.9*m+.1*d)/(1-.9**(t+1))
                vv=(.999*v+.001*d.square())/(1-.999**(t+1))
                return .05*mm/(vv.sqrt()+1e-8)
            gain=lambda d:100*(reward(x+apply(d))-reward(x))
            y=gain(draws)
            out.append(dict(B=count,optimizer=opt,independent_pairs=float(weights@y),
                       shared_sign=float((y[0]+y[-1])/2),ordinary=float(gain(original)),
                       gradient_norm=float(original.norm()),theta=x.tolist()))
    return out

def query_control():
    # Share disturbances across policies and across selectors. Rank-and-deploy one
    # of five explicit actions; pairing rule sees the same five probe returns.
    from docking import two_socket_score
    torch.manual_seed(5429)
    idx=torch.arange(16).repeat(256);ang=(idx+.5)*math.pi/16
    ax=torch.stack((ang.cos(),ang.sin()),1)
    ay=torch.stack((-ang.sin(),ang.cos()),1)
    probe=torch.tensor([[0.,0.],[.4,0.],[-.4,0.],[0.,.4],[0.,-.4]])
    def rotated(z):return torch.stack(((z*ax[:,None,None]).sum(-1),(z*ay[:,None,None]).sum(-1)),-1)
    noise=.6*torch.randn(len(idx),1,32,2)
    observed=two_socket_score(rotated(probe[None,:,None]+noise),torch.zeros(2),1.4,.64).mean(-1)
    def actual(z):return .64*two_socket_score(rotated(z[:,:,None]).squeeze(2),torch.zeros(2),1.4,1.)
    pick=observed.argmax(1)
    direct=actual(probe[None].expand(len(idx),-1,-1))[torch.arange(len(idx)),pick]
    h,_=directions(1.4)
    moves=.8*torch.stack((h[:2].mean(0),h[[0,2]].mean(0),torch.zeros(2)))
    f=torch.stack((observed[:,1]+observed[:,2]-2*observed[:,0],observed[:,3]+observed[:,4]-2*observed[:,0],torch.zeros_like(direct)),1)
    sel=(f*moves.square().sum(1)).argmax(1)
    coupled=actual(moves[None].expand(len(idx),-1,-1))[torch.arange(len(idx)),sel]
    # Also directly evaluate the actual candidate steps with the same rollout count.
    options=torch.stack((moves[2],moves[0],-moves[0],moves[1],-moves[1]))
    measured=two_socket_score(rotated(options[None,:,None]+noise),torch.zeros(2),1.4,.64).mean(-1)
    direct_candidate=actual(options[None].expand(len(idx),-1,-1))[torch.arange(len(idx)),measured.argmax(1)]
    base=.64*math.exp(-.98)
    return {k:float(100*(x.mean()-base)) for k,x in [('direct_probe',direct),('direct_candidate',direct_candidate),('curvature',coupled)]}
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    cold=[]
    for u in (0,.025,.1,.3,.6):
        for direction in ([1.,0.],[0.,1.]):
            z=torch.zeros(2)
            cold.extend(audit(u*torch.tensor(direction),z,z,0))
    hot=[]
    for seed in range(32):
        torch.manual_seed(6102+seed)
        x=torch.zeros(2);m=x.clone();v=x.clone();goals=torch.tensor(G)
        for t in range(1,65):
            g=goals[torch.randint(4,(32,))]
            d=gradient(x.expand_as(g),g).mean(0)
            m=.9*m+.1*d;v=.999*v+.001*d.square()
            x+=.005*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-8)
        hot.append(audit(x,m,v,64))
    print(json.dumps(dict(cold=cold,warm=hot,queries=query_control())))
