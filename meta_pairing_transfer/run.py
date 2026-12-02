"""One-step meta-learning on rotated requested docking goals. CUDA only."""
import json, math, sys
import torch
from torch import nn
from docking import directions

def task(angle, probes, noise, spacing=1.4):
    axis=torch.stack((angle.cos(),angle.sin()),-1)[:,None,None,:]*spacing
    x=probes[None,:,None,:]+noise[:,None,:,:]
    return .5*sum((-(x+s*axis).square().sum(-1)/1.28).exp() for s in (-1,1))

def run(seed, diverse=False):
    torch.manual_seed(8004+seed)
    h,_=directions(1.4)
    d=.8*(h[:,None]+h[None,:])/2
    # Three perfect matchings of four distinct achieved labels.
    match=torch.tensor([[1,0,3,2],[2,3,0,1],[3,2,1,0]])
    probes=torch.tensor([[0.,0.],[.4,0],[-.4,0],[0,.4],[0,-.4]])
    def data(idx,offset,spacing=1.4,n=32):
        a=(idx+offset)*math.pi/16
        physical=task(a,probes,.6*torch.randn(len(a),n,2),spacing).mean(-1)
        features=torch.stack([physical[:,i]+physical[:,i+1]-2*physical[:,0] for i in [1,3]],1)*40
        axis=spacing*torch.stack((a.cos(),a.sin()),1)[:,None,:]
        x=d.reshape(1,16,2)
        J=.32*sum((-(x+s*axis).square().sum(-1)/2).exp() for s in (-1,1))
        gains=100*(J.reshape(-1,4,4)[:,torch.arange(4),match].mean(-1)-.64*math.exp(-spacing**2/2))
        return features,gains
    model=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,3)).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.015)
    for iteration in range(240):
        spacing=(.7,.9,1.3,1.5,1.8,2.)[iteration%6] if diverse else 1.4
        f,y=data(torch.randint(16,(64,)),0.,spacing)
        # Exact expectation of post-inner-step return over the three pairings.
        loss=-(model(f).softmax(-1)*y).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
    idx=torch.arange(16).repeat(128)
    def evaluate(spacing,n):
        f,y=data(idx,.5,spacing,n)
        def val(k): return y.gather(1,k[:,None]).mean().item()
        # Quadratic score from axial finite differences, including the zero move.
        length2=d[torch.arange(4),match].square().sum(-1).mean(-1)
        approx=torch.cat((f,torch.zeros_like(f[:,:1])),1)*length2
        return dict(spacing=spacing,n=n,seed=seed, learned=val(model(f).argmax(1)), shuffled=val(model(f[torch.randperm(len(f))]).argmax(1)),
                    curvature=val(approx.argmax(1)), fixed=y.mean(0).max().item(),random=y.mean().item(),
                    oracle=y.max(1).values.mean().item())
    return [evaluate(s,n) for s in (.8,1.,1.4,1.9) for n in (2,8,32)]
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    for seed in range(12): print(json.dumps(run(seed, "--diverse" in sys.argv)),flush=True)
