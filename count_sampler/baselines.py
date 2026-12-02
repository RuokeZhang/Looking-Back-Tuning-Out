import torch,math,json
from docking import directions,G
from run import ret,binom,gradient
def crossing(axis):
    lo,hi=0.,.6
    z=torch.zeros(2);g=torch.tensor(G);scale=directions(1.4)[1]
    for _ in range(44):
        u=(lo+hi)/2;x=u*axis
        h=gradient(x.expand_as(g),g)
        coupled=ret(x+.8/scale*h.reshape(2,2,2).mean(1)).mean()
        ordinary=ret(x+.8/scale*gradient(x,z))
        if ordinary<coupled:lo=u
        else:hi=u
    return [u,gradient(x,z).norm().item()]
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    h=directions(1.4)[0][0];z=torch.zeros(2);mixed=0.
    for n in range(257):
        w=math.comb(256,n)*.8**n*.2**(256-n)
        k=(2*torch.arange(n+1)-n)/256;p=binom(n)
        a,b=torch.meshgrid(k*h[0],k*h[1],indexing='ij')
        mixed+=w*(p@(100*(ret(.8*torch.stack((a,b),-1))-ret(z)))@p).item()
    print(json.dumps(dict(iid80=mixed,horizontal=crossing(torch.tensor([1.,0.])),vertical=crossing(torch.tensor([0.,1.])))))
