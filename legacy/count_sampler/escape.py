"""One structured replay step when progress stalls, then resume ordinary Adam."""
import json, math
import torch
from docking import G,TAU,SIGMA
def grad(x,goal,s):
    r=x-goal/2
    a=torch.tensor([s,0.])
    delta=torch.stack((r-a,r+a),-2)
    return -.64*(delta*(-delta.square().sum(-1,keepdim=True)/2).exp()).mean(-2)
def value(x,s):
    delta=torch.tensor([s,0.])
    return .32*sum((-(x+k*delta).square().sum(-1)/2).exp() for k in [-1,1])
def trial(s,start,angle,seed):
    torch.manual_seed(seed)
    n=512;steps=128;lr=.005
    axis=torch.tensor([math.cos(angle),math.sin(angle)])
    axis=torch.where(axis.abs()<1e-14,0.,axis)
    def rotate(x):return torch.stack((x@axis,-x[...,0]*axis[1]+x[...,1]*axis[0]),-1)
    def original(x):
        g=grad(rotate(x),torch.zeros(2),s)
        return torch.stack((g[...,0]*axis[0]-g[...,1]*axis[1],g[...,0]*axis[1]+g[...,1]*axis[0]),-1)
    initial=torch.randn(n,2)*start
    names=('ordinary','iid_once','coherent_once','random_once','coherent_always','balanced_once','imbalance_half','imbalance_eighth','imbalance_min','small_random')
    x=initial.expand(len(names),-1,-1).clone();m=torch.zeros_like(x);v=m.clone()
    kicked=torch.zeros(n,dtype=torch.bool)
    log={};summ=torch.zeros(len(names));labels=torch.tensor(G)
    for t in range(1,steps+1):
        d=original(x)
        # Until first intervention all one-shot methods follow exactly the ordinary path.
        use=(~kicked)&(d[0].norm(dim=1)<.005);kicked|=use
        side=torch.randint(2,(n,))
        counts=torch.distributions.Multinomial(256,probs=torch.ones(4)/4).sample((n,))/256
        h=grad(x[:,:,None,:],labels,1.4)
        halves=h.reshape(len(names),n,2,2,2).mean(3)
        batch=halves[:,torch.arange(n),side,:]
        rand=torch.randn(n,2);rand=rand/rand.norm(dim=1,keepdim=True)*batch[3].norm(dim=1,keepdim=True)
        mean=h.mean(2)
        def tilt(i,r):return mean[i]+r*(batch[i]-mean[i])
        for idx,candidate in ((6,tilt(6,.5)),(7,tilt(7,.125)),(8,tilt(8,1/64)),(9,rand/64),(1,(counts[:,:,None]*h[1]).sum(1)),(2,batch[2]),(3,rand),(5,h[5].mean(1))):
            d[idx]=torch.where(use[:,None],candidate,d[idx])
        d[4]=batch[4]
        m=.9*m+.1*d;v=.999*v+.001*d.square()
        x+=lr*m/(1-.9**t)/((v/(1-.999**t)).sqrt()+1e-8)
        gain=100*(value(rotate(x),s)-value(rotate(initial),s))
        summ+=gain.mean(1)
        if t in (1,16,64,128):log[t]=dict(zip(names,gain.mean(1).tolist()))
    return dict(spacing=s,start_sd=start,angle=angle,seed=seed,trigger=kicked.double().mean().item(),gains=log,auc=dict(zip(names,(summ/steps).tolist())))
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    for s in (.8,1.4,1.9):
        for start in (0.,.01,.1):
            for angle in (0.,math.pi/4,math.pi/2):
                print(json.dumps(trial(s,start,angle,91788)),flush=True)
