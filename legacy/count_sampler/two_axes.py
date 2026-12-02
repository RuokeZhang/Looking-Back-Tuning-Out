"""Batch fractions on both axes; feasible counts with 256 slots through K=16."""
import json, torch
from run import warm,gradient,ret,choices
from docking import G,two_socket_score
def trial(seed):
    x,m,v=warm(seed);h=gradient(x.expand(4,2),torch.tensor(G))
    torch.manual_seed(seed+70000)
    rad=.08
    probes=torch.tensor([[0.,0.],[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])*rad
    q=two_socket_score(x+probes[:,None]+.6*torch.randn(64,2),torch.zeros(2),1.4,.64).mean(1)
    grad=(q[[1,3]]-q[[2,4]])/(2*rad)
    diag=(q[[1,3]]+q[[2,4]]-2*q[0])/rad**2
    cross=(q[5]-q[6]-q[7]+q[8])/(4*rad**2)
    def adam(raw):return .05*(.9*m+.1*raw)/(1-.9**65)/(((.999*v+.001*raw.square())/(1-.999**65)).sqrt()+1e-8)
    ordg=gradient(x,torch.zeros(2))
    out={}
    for n in (2,4,8,16):
        f=torch.arange(n+1)/n
        u,w=torch.meshgrid(f,f,indexing='ij')
        counts=256*torch.stack(((1-u)*(1-w),(1-u)*w,u*(1-w),u*w),-1)
        assert torch.equal(counts,counts.round())
        i,j,p=choices(n);i=i//(128//n);j=j//(128//n)
        def expectations(z):
            along_x=p[:,None]*z[i,:]+(1-p[:,None])*z[j,:]
            return p*along_x[:,i]+(1-p)*along_x[:,j]
        for name,offset in [('pure',0.),('residual',ordg-h.mean(0))]:
            delta=adam(counts@h/256+offset)
            score=delta@grad+.5*delta.square()@diag+cross*delta[:,:,0]*delta[:,:,1]
            y=100*(ret(x+delta)-ret(x))
            vals=expectations(y)
            out[f'{name}_{n}']=[vals.flatten()[expectations(score).argmax()].item(),vals.max().item()]
    return out
if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
    print(json.dumps([trial(301200+s) for s in range(64)]))
