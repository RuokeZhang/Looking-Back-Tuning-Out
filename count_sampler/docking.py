"""Fixed-marginal hindsight pairing on a smooth stochastic docking task. CUDA only."""
import itertools
import json
import math
import torch

DTYPE = torch.float64
TAU = .8
SIGMA = .6
G = [(s, t * 1.6) for s in (-1, 1) for t in (-1, 1)]


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE, device="cuda")


def two_socket_score(x, g, separation, variance):
    offset = x - g
    delta = torch.zeros_like(offset)
    delta[..., 0] = separation
    terms = [(-(offset + sign * delta).square().sum(-1)/(2*variance)).exp()
             for sign in (-1, 1)]
    return (terms[0] + terms[1]) / 2


def critic(a, g, separation):
    variance = TAU**2 + SIGMA**2
    return TAU**2/variance * two_socket_score(a, g, separation, variance)


def replay_log(separation, seed=31729, size=4096):
    """Physical episodes aimed at the original center; label achieved docking stations."""
    torch.manual_seed(seed)
    g = tensor(G)
    aims = torch.randint(4,(size,),device="cuda")
    signs = torch.randint(2,(size,),device="cuda")*2-1
    a = g[aims].clone()
    a[:,0] += signs*separation
    x = a + SIGMA*torch.randn_like(a)
    docks = torch.stack([g+tensor([sign*separation,0.]) for sign in (-1,1)],1)
    distances = (x[:,None,None,:]-docks).square().sum(-1).amin(-1)
    dist, label = distances.min(-1)
    accepted = torch.bincount(label[dist <= .28**2], minlength=4)
    assert accepted.min().item()>0
    return accepted.tolist()


def directions(separation):
    # DDPG actor a_theta(g)=theta+g/2. Every actor sample uses the same initial state.
    g=tensor(G)
    theta=torch.zeros_like(g, requires_grad=True)
    h,=torch.autograd.grad(critic(theta+.5*g,g,separation).sum(),theta)
    # One global learning-rate scalar; relative weights or marginal frequencies do not change.
    norm=h.norm(dim=-1).max()
    return h/norm, norm


def run_case(separation, radius=.8):
    original=tensor([0.,0.])
    zero=original.clone().requires_grad_(True)
    J=lambda x: critic(x,original,separation)
    hess=torch.autograd.functional.hessian(J,zero)
    grad,=torch.autograd.grad(J(zero),zero)
    assert torch.equal(grad,original)
    h, scale=directions(separation)
    d=(h[:,None,:]+h[None,:,:])/2
    curvature=torch.einsum("ijk,kl,ijl->ij",d,hess,d)
    delta=J(radius*d)-J(original)
    perm=torch.tensor(list(itertools.permutations(range(4))),device="cuda")
    idx=torch.arange(4,device="cuda")
    perf=delta[idx,perm].mean(-1)
    quality=curvature[idx,perm].mean(-1)
    best=quality.argmax()
    rows={}
    for name,order in [('same label',[0,1,2,3]),('cancel transverse',[1,0,3,2]),
                       ('cancel axial',[2,3,0,1]),('cancel both',[3,2,1,0])]:
        rows[name]=dict(curvature=curvature[idx,order].mean().item(),
                        mean_delta=delta[idx,order].mean().item(),
                        min_delta=delta[idx,order].min().item())
    rows['independent']=dict(curvature=curvature.mean().item(),mean_delta=delta.mean().item())
    return dict(separation=separation,radius=radius,original=J(original).item(),
                physical_gradient=grad.tolist(), eigenvalues=torch.linalg.eigvalsh(hess).tolist(),
                physical_labels=replay_log(separation),directions=h.tolist(),gradient_scale=float(scale),
                best_permutation=perm[best].tolist(),best_curvature=quality[best].item(),
                delta_of_best=perf[best].item(),methods=rows)


def independent_audit(separation=1.4, radius=.8, n=524288, confidence=.95):
    """Simultaneous paired-return audit of 24 frozen deterministic pairing rules."""
    torch.manual_seed(98147)
    h,_=directions(separation)
    d=(h[:,None,:]+h[None,:,:])/2
    perm=torch.tensor(list(itertools.permutations(range(4))),device='cuda')
    idx=torch.arange(4,device='cuda')
    acc=tensor([0.] * len(perm)); raw_acc=acc.clone()
    original=tensor([0.,0.])
    # Each seed evaluates all displacements and the baseline at the same physical disturbance.
    for start in range(0,n,4096):
        length=min(4096,n-start)
        x=SIGMA*torch.randn((length,2),dtype=DTYPE,device="cuda")
        raw=two_socket_score(x[:,None,None,:]+radius*d,original,separation,TAU**2)
        ordinary=two_socket_score(x,original,separation,TAU**2)
        score=raw[:,idx,perm].mean(-1)
        acc+=(score-ordinary[:,None]).sum(0)
        raw_acc+=(score-raw.mean((1,2))[:,None]).sum(0)
    gains=acc/n; raw_gains=raw_acc/n
    penalty=math.sqrt(2*math.log(2*len(perm)/(1-confidence))/n)
    idx_best=torch.minimum(gains,raw_gains).argmax().item()
    return dict(n=n,confidence=confidence,penalty=penalty,perm=perm[idx_best].tolist(),
                measured_vs_ordinary=gains[idx_best].item(),measured_vs_independent=raw_gains[idx_best].item(),
                lower_vs_ordinary=gains[idx_best].item()-penalty,lower_vs_independent=raw_gains[idx_best].item()-penalty)


if __name__=="__main__":
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    cases=[run_case(x) for x in (.6,.9,1.,1.1,1.25,1.4,1.6,1.9)]
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cases=cases,
                          audit=independent_audit()),indent=2))
