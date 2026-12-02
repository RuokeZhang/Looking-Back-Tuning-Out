"""A second direction after a downhill secant. Count both gradient evaluations."""
import json
import math
import torch
from run import original

NAMES = ("ordinary", "one_bank", "retry_iid_bank", "retry_orthogonal_bank",
         "one_random", "retry_iid_random", "retry_orthogonal_random")

def trial(seed, spacing, jitter, noise_sd, n=2048):
    torch.manual_seed(seed)
    angle = torch.rand(n, 1)*math.pi
    sockets = spacing*torch.cat((angle.cos(),angle.sin()),-1)
    x0 = torch.randn(n,2)*jitter
    bank = torch.tensor([[1.,0.],[1.,1.],[0.,1.],[-1.,1.]])
    bank /= bank.norm(dim=-1,keepdim=True)
    ids = torch.randint(4,(2,n))
    signs = 2*torch.randint(2,(2,n,1))-1
    circle = torch.randn(2,n,2)
    circle /= circle.norm(dim=-1,keepdim=True)
    a,b = bank[ids]*signs
    u,w = circle
    def normal(v):
        return torch.stack((-v[:,1],v[:,0]),-1)
    first = torch.stack((a,a,a,a,u,u,u))
    other = torch.stack((b,b,b,normal(a),w,w,normal(u)))
    x = x0.expand(len(NAMES),-1,-1).clone()
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    age = torch.zeros_like(x[:,:,:1])
    initial = original(x0,sockets)[0]
    triggered = None
    gains = {}
    for step in range(1,129):
        _,g = original(x,sockets)
        g += torch.randn(n,2)*noise_sd
        if step == 1:
            g0 = g.clone()
            triggered = g0.norm(dim=-1,keepdim=True)<.005
            triggered[0]=False
        m=.9*m+.1*g
        v=.999*v+.001*g.square()
        age += 1
        nxt=x+.005*(m/(1-.9**age))/((v/(1-.999**age)).sqrt()+1e-8)
        if step <= 2:
            if step == 1:
                replace=triggered
                d=first
            else:
                replace=triggered & (((g-g0)*first).sum(-1,keepdim=True)<0)
                replace[[0,1,4]]=False
                d=other
            x=torch.where(replace,x0+.005*d,nxt)
            m=torch.where(replace,0.,m)
            v=torch.where(replace,0.,v)
            age=torch.where(replace,0.,age)
        else:
            x=nxt
        if step in (2,16,64,128):
            val=100*(original(x,sockets)[0]-initial)
            gains[step]=dict(zip(NAMES,val.mean(1).tolist()))
            for i,j in ((3,1),(3,2),(3,4),(6,4),(6,5),(3,0)):
                diff=val[i]-val[j]
                gains[step][NAMES[i]+"_minus_"+NAMES[j]]=[diff.mean().item(),diff.std().item()/math.sqrt(n)]
    return dict(seed=seed, spacing=spacing,jitter=jitter,noise_sd=noise_sd, paths=n,gains=gains)

if __name__=="__main__":
    assert torch.cuda.is_available()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float64)
    for spacing in (.8,1.4,1.9):
        for jitter in (0.,.01):
            for noise in (0.,.0003,.003):
                for seed in (84217,216001,309173,713041):
                    print(json.dumps(trial(seed,spacing,jitter,noise)),flush=True)
