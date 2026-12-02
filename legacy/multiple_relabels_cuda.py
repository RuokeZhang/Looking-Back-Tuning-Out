"""CUDA checks of a continuous-action task with a prescribed minimum useful batch size."""
import argparse
from itertools import combinations
import json
from math import comb

import torch


def physical_return(command, noise, scale):
    """The actual bounded original reward, averaged over the environment noise."""
    endpoint = (command[..., None, :] + noise).clamp(-1, 1)
    axial = endpoint[..., 0].square()
    transverse = endpoint[..., 1:].square().sum(-1)
    return .5 + scale * (axial - transverse).mean(-1)


def exact_coverage(labels, trajectories):
    return sum((-1)**j * comb(labels, j) * (1 - j / labels)**trajectories
               for j in range(labels + 1))


def experiment(m, trials, generator, device):
    dtype = torch.float64
    eye = torch.eye(m, device=device, dtype=dtype)
    simplex = (eye - 1 / m) * (m / (m - 1))**.5
    targets = torch.cat((torch.ones_like(simplex[:, :1]), m * simplex), dim=1)
    step = .5 / m
    scale = .5 / m
    # Symmetric independent coordinate disturbances. Enumerate the exact expectation.
    signs = torch.arange(2**(m+1), device=device).unsqueeze(-1)
    bits = torch.arange(m+1, device=device)
    noise = .025 * (2 * ((signs >> bits) & 1) - 1)
    noise = noise.to(dtype)
    zero = torch.zeros(m+1, device=device, dtype=dtype, requires_grad=True)
    incumbent = physical_return(zero, noise, scale)
    gradient, = torch.autograd.grad(incumbent, zero)
    assert gradient.abs().max().item() < 1e-12
    # The auxiliary goal's terminal reward is (1 + <target,state>/||target||_1)/2.
    # Its exact actor derivative is a common positive rescaling of the target.
    denom = 2 * targets.abs().sum(-1).max()
    aux = .5 + (targets * (zero + noise.mean(0))).sum(-1) / denom
    scores = torch.stack([torch.autograd.grad(a, zero, retain_graph=True)[0] for a in aux])
    directions = scores * denom
    gains = []
    for k in range(1, m+1):
        groups = torch.tensor(list(combinations(range(m), k)), device=device)
        chosen = directions[groups].mean(1)
        delta = physical_return(step * chosen, noise, scale) - incumbent
        # Independent mean uses the exact quadratic on the unclipped region.
        iid = scale * step**2 * (1 - m**2 / k)
        expected_at_best = scale * step**2 * (1 - m**2 * (m-k)/(k*(m-1)))
        assert torch.allclose(delta, torch.full_like(delta, expected_at_best), atol=1e-12)
        gains.append(dict(examples=k, finite_gain=delta.mean().item(),
                          independent_expected_gain=iid))
    coverage = []
    for n in (8, 16, 32):
        proposed = torch.randint(m, (trials, n), device=device, generator=generator)
        perturb = torch.randint(2, (trials,n,m+1), device=device, generator=generator)
        endpoints = step * targets[proposed] + .025 * (2 * perturb - 1)
        # The achieved label is the prototype closest to the physical endpoint.
        actual = torch.cdist(endpoints, step * targets).argmin(-1)
        assert torch.equal(actual, proposed)
        observed = (actual.unsqueeze(-1) == torch.arange(m, device=device)).any(1)
        eligible = observed.all(-1)
        coverage.append(dict(trajectories=n, exact=exact_coverage(m, n),
                             measured=eligible.double().mean().item()))
    return dict(minimum_distinct_labels=m, gradient=gradient.tolist(), gains=gains, coverage=coverage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--buffers', type=int, default=65536)
    options = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required.')
    device = torch.device('cuda')
    generator = torch.Generator(device=device).manual_seed(22197)
    result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  seed=22197, buffers_per_design=options.buffers,
                  settings=[experiment(m, options.buffers, generator, device) for m in (3,4,6)])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
