"""Fixed-marginal Adam batch-count selection on docking. CUDA float64."""
import json, math
import torch
from docking import G,critic,two_socket_score,directions

def gradient(x,g):
    p=x.detach().requires_grad_()
    return torch.autograd.grad(critic(p+g/2,g,1.4).sum(),p)[0].detach()
def ret(x):
    return critic(x,torch.zeros(2),1.4)
def binom(n):
    return torch.tensor([math.comb(n,i)/2**n for i in range(n+1)])
def warm(seed):
    torch.manual_seed(seed)
    x=torch.zeros(2);m=x.clone();v=x.clone()
    for t in range(1,65):
        g=torch.tensor(G)[torch.randint(4,(32,))]
        d=gradient(x.expand_as(g),g).mean(0)
        m=.9*m+.1*d;v=.999*v+.001*d.square()
        x+=.005*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-8)
    return x,m,v
def choices(n):
    # Frequencies are multiples of 1/n; every policy has E[f]=1/2.
    i,j=torch.meshgrid(torch.arange(n//2+1),torch.arange(n//2,n+1),indexing='ij')
    i,j=i.flatten(),j.flatten()
    p=(j-n/2)/(j-i).clamp_min(1)
    assert torch.allclose(p*i+(1-p)*j,torch.full_like(p,n/2))
    return i*(128//n),j*(128//n),p
def analyze(seed):
    x,m,v=warm(seed)
    labels=torch.tensor(G);h=gradient(x.expand_as(labels),labels)
    a,b=h[:2].mean(0),h[2:].mean(0)
    f=torch.arange(129)[:,None]/128
    d=(1-f)*a+f*b
    ordg=gradient(x,torch.zeros(2))
    torch.manual_seed(seed+70000)
    # Independent single-label draws, all four equiprobable.
    counts=torch.distributions.Multinomial(256,probs=torch.ones(4)/4).sample((8192,))
    iid=counts@h/256
    # Local simulator fit using nine policies, paired disturbances; same surface across all candidates.
    step=.08
    axes=torch.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])*step
    noise=.6*torch.randn(64,2)
    y=two_socket_score(x+axes[:,None]+noise,torch.zeros(2),1.4,.64).mean(1)
    g=(y[[1,3]]-y[[2,4]])/(2*step)
    diag=(y[[1,3]]+y[[2,4]]-2*y[0])/step**2
    cross=(y[5]-y[6]-y[7]+y[8])/(4*step**2)
    def proxy(z):return z@g+.5*z.square()@diag+cross*z[:,0]*z[:,1]
    answer=[]
    for lr in (.005,.05):
        for version in ['adam','no_m','fixed_v']:
            def update(raw):
                mt=.9*m if version!='no_m' else torch.zeros_like(m)
                den=(v/(1-.999**64)).sqrt() if version=='fixed_v' else ((.999*v+.001*raw.square())/(1-.999**65)).sqrt()
                return lr*(mt+.1*raw)/(1-.9**65)/(den+1e-8)
            for residual in (False,True) if version=='adam' else (False,):
                center=(a+b)/2
                raw=d-center+ordg if residual else d
                z=update(raw)
                exact=100*(ret(x+z)-ret(x));score=proxy(z)
                base=100*(ret(x+update(ordg))-ret(x))
                record=dict(seed=seed,lr=lr,version=version,residual=residual,ordinary=base.item(),
                    iid_labels=(100*(ret(x+update(iid-center+ordg if residual else iid))-ret(x))).mean().item(),
                    independent=(binom(128)@exact).item(),shared=exact[[0,-1]].mean().item(),
                    balanced=exact[64].item(),abs_y_independent=(binom(128)@z[:,1].abs()).item(),
                    abs_y_shared=z[[0,-1],1].abs().mean().item(),grid={})
                for n in (2,4,8,16,32,128):
                    i,j,p=choices(n)
                    val=p*exact[i]+(1-p)*exact[j]
                    pick=(p*score[i]+(1-p)*score[j]).argmax()
                    symmetric=score[::128//n]+score.flip(0)[::128//n]
                    k=symmetric.argmax()*(128//n)
                    record['grid'][n]=dict(oracle=val.max().item(),selected=val[pick].item(),
                        symmetric=((exact[k]+exact[128-k])/2).item())
                    assert val.max()+1e-9>=record['shared']
                assert record['grid'][128]['oracle']+1e-9>=record['independent']
                answer.append(record)
    return answer
def midpoint():
    h,_=directions(1.4)
    p=binom(256);s=(2*torch.arange(257)/256-1)
    x,y=torch.meshgrid(s*h[0,0],s*h[0,1],indexing='ij')
    return (100*p@(ret(.8*torch.stack((x,y),-1))-ret(torch.zeros(2)))@p).item()
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    print(json.dumps(dict(iid_center=midpoint(),runs=[analyze(301200+s) for s in range(64)])))
