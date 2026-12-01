"""Two-stage continuous-action final/future HER at an exact physical saddle. CUDA only."""
import json
import math
import torch as t

C = 1 / math.sqrt(2 * math.pi)
RATES = (8, 16, 32, 64)
COPIES = (1, 2, 4, 8)
RADIUS = 0.5
EPS = 1e-13


def success(theta):
    centered = .5 * t.erf(theta[..., :2] / math.sqrt(2))
    return .5 + 2 * centered[..., 0] * centered[..., 1]


def command(theta, goal, stage):
    return theta[stage] + goal * theta[stage + 2]


def physical_critic(theta, goal, stage, first_sign, action):
    # Differentiate only the actor's current command; hold pi in the critic fixed.
    prob = t.special.ndtr(action)
    future = t.special.ndtr(command(theta, goal, 1).detach())
    if goal == 2:
        return action * 0. + (1. if stage == 0 else 0.)
    if stage == 0:
        if goal == 0:
            return prob * future + (1-prob) * (1-future)
        if goal == 1:
            return prob * (1-future)
        return (1-prob) * future
    if goal == 0:
        return prob if first_sign == 1 else 1-prob
    if goal == 1:
        return 1-prob if first_sign == 1 else prob*0.
    return prob if first_sign == -1 else prob*0.


def score(goal, stage, first_sign=1):
    theta = t.zeros(4, requires_grad=True)
    action = command(theta, goal, stage)
    return t.autograd.grad(physical_critic(theta, goal, stage, first_sign, action), theta)[0]


def payoff_step(update, normalized=False):
    if normalized:
        length = t.linalg.vector_norm(update, dim=-1, keepdim=True)
        return success(RADIUS * update / length.clamp_min(1e-15)) - .5
    return success(2 * update) - .5


def probability(n, p_r, p_l):
    return 1-(1-p_r)**n-(1-p_l)**n+(1-p_r-p_l)**n


def population():
    x = t.zeros(4, requires_grad=True)
    grad = t.autograd.grad(success(x), x)[0]
    hessian = t.autograd.functional.hessian(success, x)
    assert float(grad.abs().max()) == 0.
    truth = t.zeros_like(hessian)
    truth[0,1] = truth[1,0] = 1/math.pi
    t.testing.assert_close(hessian, truth, atol=2e-15, rtol=0.)
    probs=t.tensor([3/8,1/8,3/8,1/8])  # ++, +-, -+, --
    goals=[0,1,-1,0]
    signs=[1,1,-1,-1]
    raw_stages=[]
    for stage in range(2):
        raw_stages.append(probs @ t.stack([score(g,stage,s) for g,s in zip(goals,signs)]))
    ordinary=(score(0,0)+.5*score(0,1,1)+.5*score(0,1,-1))/2
    chosen=.2*ordinary+.4*(score(1,0)+score(-1,1,-1))
    assert float(ordinary.abs().max())<1e-15
    cases={"ordinary":ordinary,"raw_final":.2*ordinary+.4*(raw_stages[0]+raw_stages[1]),
           "raw_future":.2*ordinary+.4*(.5*raw_stages[0]+raw_stages[1]),"weighted":chosen}
    results={}
    for label,v in cases.items():
        u=v/t.linalg.vector_norm(v).clamp_min(1e-15)
        results[label]={"update":v.tolist(),"directional_curvature":float(u@hessian@u),
                        "gain_eta2_points":float(100*payoff_step(v)),
                        "gain_radius_half_points":float(100*payoff_step(v,True))}
    # Actor constrained to theta_2=-theta_1: global maximum at zero.
    tie_vec = t.tensor([1.,-1.,0.,0.])/math.sqrt(2)
    scalar_hessian=float(tie_vec@hessian@tie_vec)
    assert scalar_hessian < 0
    assert float(payoff_step(tie_vec*.1))<0
    # With only L, any mixture of its two stage updates has x*y <= 0.
    mix=t.linspace(0,1,1001)[:,None]
    restricted=mix*score(-1,0)+(1-mix)*score(-1,1,-1)
    assert float(payoff_step(restricted).max())<1e-15
    return dict(grad=grad.tolist(),hessian=hessian.tolist(),cases=results,
                gated_blocks={"first_R":score(1,0).tolist(),"second_L":score(-1,1,-1).tolist()},
                constrained_negative_curvature=scalar_hessian,only_L_best_gain=float(payoff_step(restricted).max()))


def finite(n, k, mode, repetitions=65536):
    chunk=1024
    stats=t.zeros(5,3)
    min_gain=t.tensor(1.)
    # A Gaussian behavior command plus independent unit Gaussian actuator noise
    # produce balanced stage 1 signs and .75 probability of a positive stage 2 sign.
    bias=math.sqrt(2)*.6744897501960817
    for _ in range(repetitions//chunk):
        dim=(chunk,n)
        first=(t.randn(dim)+t.randn(dim))>0
        second=(bias+t.randn(dim)+t.randn(dim))>0
        r=first&~second
        l=(~first)&second
        gate=(first==second)
        # At t1 the intermediate time-goal has zero actor derivative.
        proposals=t.full(dim,float(k))
        selected=proposals if mode=='final' else t.binomial(proposals, t.full(dim,.5))
        ratio=selected/k
        z=t.zeros(chunk)
        sign=first.double()*2-1
        orig=C/2*t.stack([z,sign.mean(1),z,z],dim=1)
        grad_first=.5*ratio*(r.double()-l.double())
        grad_second=gate*sign+l.double()-r.double()
        param_first=.5*ratio*(r.double()+l.double())
        param_second=-l.double()-r.double()
        raw=.2*orig+.4*C*t.stack([grad_first.mean(1),grad_second.mean(1),
                                  param_first.mean(1),param_second.mean(1)],dim=1)
        eligible=((r&(selected>0)).any(1)&l.any(1))
        weighted=t.where(eligible[:,None],.2*orig+.4*C*t.tensor([.5,1.,.5,-1.]),orig)
        updates=t.stack((orig,raw,weighted))
        delta=payoff_step(updates)
        delta_radius=payoff_step(updates,True)
        stats[0]+=(delta>EPS).sum(1);stats[1]+=(delta< -EPS).sum(1)
        stats[2]+=delta.sum(1);stats[3]+=delta_radius.sum(1);stats[4]+=(delta_radius>EPS).sum(1)
        assert t.equal(delta[2]>EPS,eligible)
        assert float(delta[0].abs().max())<1e-15
        min_gain=t.minimum(min_gain,t.where(eligible,delta[2],1.).min())
    stats/=repetitions
    exact=probability(n,.125*(1 if mode=='final' else 1-.5**k),.375)
    mcse=math.sqrt(exact*(1-exact)/repetitions)
    return {"n":n,"k":k,"mode":mode,"repetitions":repetitions,"exact_help":exact,
            "weighted_mc_se":mcse,"labels":["ordinary","raw","weighted"],
            "help":stats[0].tolist(),"harm":stats[1].tolist(),
            "mean_gain_eta2_points":(100*stats[2]).tolist(),
            "mean_gain_radius_half_points":(100*stats[3]).tolist(),
            "help_radius_half":stats[4].tolist(),"smallest_observed_gated_gain_eta2_points":float(min_gain*100)}


if __name__ == '__main__':
    if not t.cuda.is_available(): raise RuntimeError("A CUDA GPU is required.")
    t.set_default_device('cuda');t.set_default_dtype(t.float64);t.manual_seed(749312)
    fin=[finite(n,k,'future') for n in RATES for k in COPIES]
    fin.extend(finite(n,1,'final') for n in RATES)
    print(json.dumps({"device":t.cuda.get_device_name(),"torch":t.__version__,"seed":749312,
                      "population":population(),"finite":fin},indent=2))
