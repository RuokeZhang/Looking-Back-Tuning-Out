"""Small held-out, variance-sensitive audit of frozen docking-policy pairings. CUDA only."""
import itertools
import json
import math

import torch

from docking import DTYPE, SIGMA, TAU, directions, tensor, two_socket_score


def evaluate(n, seed=571342):
    torch.manual_seed(seed)
    separation, step = 1.4, .8
    h, _ = directions(separation)
    d = (h[:,None,:] + h[None,:,:]) / 2
    g = tensor([0.,0.])
    noise = SIGMA * torch.randn((n,2), device="cuda", dtype=DTYPE)
    all_rewards = two_socket_score(noise[:,None,None,:] + step*d,g,separation,TAU**2)
    baseline = two_socket_score(noise,g,separation,TAU**2)
    perms = torch.tensor(list(itertools.permutations(range(4))),device="cuda")
    rewards = all_rewards[:,torch.arange(4,device="cuda"),perms].mean(-1)
    gains = torch.stack((rewards-baseline[:,None],rewards-all_rewards.mean((1,2))[:,None]),-1)
    # Each iid observation averages all possible pair choices at one shared simulator seed.
    # Bounded difference range is [-1,1]. Apply the one-sided empirical Bernstein bound
    # to 24 proposals and two reference samplers, controlling the union at delta=.05.
    log_term = math.log(2 * len(perms) * 2 / .05)
    penalty = (2*gains.var(0,correction=1)*log_term/n).sqrt() + 14*log_term/(3*(n-1))
    lower = gains.mean(0) - penalty
    pick = lower.min(-1).values.argmax()
    return dict(seed=seed,n=n,permutation=perms[pick].tolist(),gains=gains.mean(0)[pick].tolist(),
                penalties=penalty[pick].tolist(),lower=lower[pick].tolist(),
                certified=bool(lower[pick].min()>0),independent_source="Gaussian disturbance")


if __name__=="__main__":
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    # Each fixed-budget analysis has its own stated simultaneous 95% bound.
    cases=[evaluate(n,571342+i) for i,n in enumerate((512,2048,8192))]
    print(json.dumps(dict(device=torch.cuda.get_device_name(),cases=cases),indent=2))
