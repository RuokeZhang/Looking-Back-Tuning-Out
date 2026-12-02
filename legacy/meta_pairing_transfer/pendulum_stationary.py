"""Conditional-update stress test on the continuous Gymnasium Pendulum-v1 equations.

CUDA only. Run: python3 pendulum_stationary.py --output pendulum_stationary.json
"""
import argparse
import json
import math
from pathlib import Path
import torch

HORIZON = 16
BLOCK = 8
TORQUE_COST = .001
GOAL_FEATURE = .30
PHASES = (2, 10)
STEPS = (.05, .15, .30)


def step(angle, velocity, action):
    """Gymnasium gravity=10, unit length/mass, dt=.05; action normalized to ±1."""
    torque = 2 * action.clamp(-1,1)
    velocity = (velocity + .05*(15*angle.sin()+3*torque)).clamp(-8,8)
    return angle + .05*velocity, velocity


def actor(theta, goal, time):
    return (theta[...,time//BLOCK]+GOAL_FEATURE*goal.sin()).tanh()


def resets(which):
    if which=="upright":
        return torch.zeros(1), torch.zeros(1)
    # Fixed, explicitly discrete distribution of continuous physical start states.
    a, v = torch.meshgrid(torch.linspace(math.pi-.30,math.pi-.03,8),
                          torch.linspace(-.25,.25,4), indexing="ij")
    a,v=a.flatten(),v.flatten()
    return torch.cat((a,-a)),torch.cat((v,-v))


def physical_return(theta, reset):
    a0,v0=resets(reset)
    leading=(1,)*(theta.ndim-1)
    a=a0.reshape(leading+(-1,)); v=v0.reshape(leading+(-1,))
    cost=torch.zeros_like(theta[...,0])
    for t in range(HORIZON):
        u=theta[...,t//BLOCK].tanh()
        a,v=step(a,v,u[...,None]); cost=cost+TORQUE_COST/HORIZON*(2*u).square()
    return ((1+a.cos())/2).mean(-1)-cost


def bank(seed,n):
    torch.manual_seed(seed)
    initial,vel=resets("hanging")
    idx=torch.randint(len(initial),(n,))
    a,v=initial[idx],vel[idx]
    angles=[a]; velocities=[v]
    # Physical trajectories with continuous, temporally correlated exploratory torques.
    held=2*torch.rand(n)-1
    for t in range(HORIZON):
        if t%4==0: held=2*torch.rand(n)-1
        u=(.90*held+.18*torch.randn(n)).clamp(-1,1)
        a,v=step(a,v,u); angles.append(a);velocities.append(v)
    angles=torch.stack(angles,1); velocities=torch.stack(velocities,1)
    def mirror(v): return torch.cat((v,-v))
    cols=[]
    for t in PHASES:
        j=torch.randint(t+1,HORIZON+1,(n,))
        goals=angles[torch.arange(n),j]
        cols.append((mirror(angles[:,t]),mirror(velocities[:,t]),mirror(goals)))
    return cols


def actor_contribution(column, t, relabel):
    angle,velocity,goals=column
    if not relabel: goals=torch.zeros_like(goals)
    # One exact deterministic PG transition: differentiate the critic only in the
    # current action, then multiply by the current-stage policy derivative.
    frozen=(GOAL_FEATURE*goals.sin()).tanh()
    current=frozen.clone().requires_grad_()
    cost=torch.zeros_like(goals)
    for k in range(t,HORIZON):
        u=current if k==t else frozen
        cost=cost+TORQUE_COST/HORIZON*(2*u).square()
        angle,velocity=step(angle,velocity,u)
    value=(1+(angle-goals).cos())/2-cost
    da=torch.autograd.grad(value.sum(),current)[0]
    return (da*(1-frozen.square())).detach()


def trial(seed, n, data):
    columns=bank(seed,n)
    hg=[actor_contribution(c,t,True) for c,t in zip(columns,PHASES)]
    og=[actor_contribution(c,t,False) for c,t in zip(columns,PHASES)]
    # Common positive LR scaling for every replay method in the same bank.
    # Neither the curvature nor the outcome is used here.
    scale=torch.stack([g.abs().max() for g in hg+og]).max()
    hg=[g/scale for g in hg];og=[g/scale for g in og]
    out={}
    for reset,ref in data.items():
        H=torch.tensor(ref["hessian"])
        h0,h1=hg
        order0=h0.argsort()
        order1=h1.argsort(descending=bool(H[0,1]<0))
        a,b=torch.meshgrid(h0,h1,indexing="ij")
        c,d=torch.meshgrid(og[0],og[1],indexing="ij")
        dirs={"ordinary_independent":torch.stack((c.flatten(),d.flatten()),-1),
              "HER_independent":torch.stack((a.flatten(),b.flatten()),-1),
              "HER_coupled":torch.stack((h0[order0],h1[order1]),-1),
              "HER_anti":torch.stack((h0[order0],h1[order1.flip(0)]),-1)}
        rr={}
        for name,u in dirs.items():
            k=(u*(u@H)).sum(-1)
            rr[name]={"mean_direction":u.mean(0).tolist(),"mean_norm_sq":u.square().sum(-1).mean().item(),
                      "mean_curvature":k.mean().item(),"gains":{}}
            for eta in STEPS:
                delta=physical_return(eta*u,reset)-ref["base"]
                rr[name]["gains"][str(eta)]={"mean":delta.mean().item(),"min":delta.min().item(),
                                            "p_improve":(delta>1e-12).double().mean().item()}
        assert max(abs(rr[m]["mean_norm_sq"]-rr["HER_independent"]["mean_norm_sq"])
                   for m in ("HER_coupled","HER_anti"))<1e-12
        out[reset]=rr
    return dict(seed=seed,scale=scale.item(),rows=out)


def main(args):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    torch.set_default_device("cuda");torch.set_default_dtype(torch.float64)
    data={}
    for reset in ("hanging","upright"):
        theta=torch.zeros(2,requires_grad=True)
        value=physical_return(theta,reset)
        g=torch.autograd.grad(value,theta)[0]
        H=torch.autograd.functional.hessian(lambda x:physical_return(x,reset),theta)
        eig=torch.linalg.eigvalsh(H)
        assert g.abs().max().item()<1e-12
        data[reset]=dict(base=value.item(),gradient=g.tolist(),hessian=H.tolist(),eigenvalues=eig.tolist())
    trials=[trial(614780+s,args.trajectories,data) for s in range(args.seeds)]
    summary={}
    for reset in data:
        rr={}
        for method in trials[0]['rows'][reset]:
            by_step={}
            for eta in STEPS:
                vals=torch.tensor([j['rows'][reset][method]['gains'][str(eta)]['mean'] for j in trials])
                by_step[str(eta)]=dict(mean=vals.mean().item(),se=(vals.std()/math.sqrt(len(vals))).item())
            rr[method]=by_step
        diffs=torch.tensor([j['rows'][reset]['HER_coupled']['gains']['0.15']['mean']-
                            j['rows'][reset]['HER_independent']['gains']['0.15']['mean'] for j in trials])
        rr['paired_coupled_minus_independent_eta_015']=dict(mean=diffs.mean().item(),
             se=(diffs.std()/math.sqrt(len(diffs))).item(), min=diffs.min().item(),max=diffs.max().item())
        summary[reset]=rr
    payload=dict(device=torch.cuda.get_device_name(),version=torch.__version__,horizon=HORIZON,
                 rows_per_marginal=2*args.trajectories,independent_exploration_trajectories=args.trajectories,
                 seeds=args.seeds,steps=STEPS,phase_times=PHASES,original=data,summary=summary,trials=trials)
    Path(args.output).write_text(json.dumps(payload,indent=2))
    print(json.dumps(dict(original=data,summary=summary),indent=1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=12);p.add_argument('--trajectories',type=int,default=32)
    p.add_argument('--output',default='pendulum_stationary.json')
    main(p.parse_args())
