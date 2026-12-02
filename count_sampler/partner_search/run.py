"""Two-proposal docking search. The original socket angle is hidden from all samplers."""
import json
import math
import torch

METHODS = ("ordinary", "single", "iid_bank", "distinct_bank", "orthogonal_bank",
           "iid_sphere", "orthogonal_sphere")

def original(x, sockets):
    offsets = torch.stack((x - sockets, x + sockets))
    weights = .32 * (-offsets.square().sum(-1, keepdim=True) / 2).exp()
    return weights.sum(0).squeeze(-1), -(offsets * weights).sum(0)

def measured(x, sockets, noise):
    # Antithetic disturbances and both sockets, shared across all candidates.
    value = torch.zeros(x.shape[:-1])
    for sign in (-1, 1):
        for flip in (-1, 1):
            offset = x.unsqueeze(-2) - sign * sockets.unsqueeze(-2) + flip * noise
            value += (-offset.square().sum(-1) / (2 * .8**2)).exp().mean(-1) / 4
    return value

def trial(seed, spacing, jitter, n=2048):
    torch.manual_seed(seed)
    angle = torch.rand(n, 1) * math.pi
    sockets = spacing * torch.cat((angle.cos(), angle.sin()), -1)
    x0 = torch.randn(n, 2) * jitter
    noise = torch.randn(n, 32, 2) * .6
    bank = torch.tensor([[1., 0.], [1., 1.], [0., 1.], [-1., 1.]])
    bank /= bank.norm(dim=-1, keepdim=True)
    first = torch.randint(4, (n,))
    signs = 2 * torch.randint(2, (2, n, 1)) - 1
    theta = torch.rand(2, n, 1) * math.pi
    sphere = torch.cat((theta.cos(), theta.sin()), -1)
    normal = torch.stack((-sphere[0,:,1], sphere[0,:,0]), -1)
    a = bank[first]
    candidates = [(a, a), (a, a), (a, bank[torch.randint(4, (n,))]),
                  (a, bank[(first + torch.randint(1,4,(n,))) % 4]),
                  (a, bank[(first + 2) % 4]), (sphere[0], sphere[1]), (sphere[0], normal)]
    score0 = measured(x0, sockets, noise)
    _, g = original(x0, sockets)
    # One fixed-radius parameter perturbation followed by ordinary Adam with zero moments.
    # Search only on stalls. The central difference chooses a line; sign is independent.
    starts = []
    eligible = g.norm(dim=-1) < .005
    for idx, lines in enumerate(candidates):
        d = torch.stack(lines)
        margin = (measured(x0 + .10*d, sockets, noise) +
                  measured(x0 - .10*d, sockets, noise)) / 2 - score0
        best = margin.argmax(0)
        pick = (d * signs)[best, torch.arange(n)]
        use = eligible & (margin.max(0).values > 0) & (idx != 0)
        starts.append(x0 + .005 * pick * use[:,None])
    x = torch.stack(starts)
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    base = original(x0, sockets)[0]
    out = {}
    for step in range(128):
        val, grad = original(x, sockets)
        if step in (0,15,63,127):
            gains = (val - base) * 100
            out[step+1] = dict(zip(METHODS,gains.mean(1).tolist()))
            for j in (2,3,5,6):
                diff = gains[4] - gains[j]
                out[step+1]["paired_vs_"+METHODS[j]] = [diff.mean().item(),diff.std().item()/math.sqrt(n)]
        m = .9*m + .1*grad
        v = .999*v + .001*grad.square()
        x = x + .005*(m/(1-.9**(step+1)))/((v/(1-.999**(step+1))).sqrt()+1e-8)
    return dict(seed=seed, spacing=spacing, jitter=jitter, paths=n, eligible=eligible.double().mean().item(), gains=out)

if __name__ == "__main__":
    assert torch.cuda.is_available()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float64)
    for spacing in (.8,1.4,1.9):
        for jitter in (0.,.01,.1):
            for seed in (84217,216001,309173,713041):
                print(json.dumps(trial(seed,spacing,jitter)),flush=True)
