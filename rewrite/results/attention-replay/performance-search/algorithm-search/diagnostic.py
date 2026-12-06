import json
import numpy as np
import jax
import jax.numpy as jnp
import her_slk as trainer
from rules import compile_rule

def measure(name):
    path = f"results/ablation_k8_{name}/2026122400.npz"
    with np.load(path) as data:
        weights = jnp.array(data["weights"])
        trainer.loss_rule = compile_rule("loss",data["loss"].item())
        seeds = data["seed"]
        expected = data["final"]
    trainer.replay_rule = compile_rule("replay",json.load(open("state/proposal_05.json"))["replay"])
    phase = trainer.make_phase(trainer.CODE["canon"], trainer.NU)
    def one(seed):
        key = jax.random.PRNGKey(seed)
        _,result = phase(jax.random.fold_in(key,1),jax.random.fold_in(key,2),weights)
        return result["final"], result["ordinary"],result["goal"],result["initial"],result["changed"]
    final,dist,goal,initial,changed = jax.device_get(jax.jit(jax.vmap(one))(seeds))
    np.testing.assert_allclose(final[:,1:],expected[:,1:],atol=1e-6)
    def metrics(d):
        return dict(any_goal=(d.min(2)<.1).mean(1).tolist(),correct=(np.take_along_axis(d,goal[...,None],axis=2)<.1).mean((1,2)).tolist(),nearest_distance=d.min(2).mean(1).tolist())
    return dict(seeds=seeds.tolist(),initial=metrics(initial),end=metrics(dist),response=(np.abs(dist-changed).max(2)>.001).mean(1).tolist())
for name in ["chr","guided"]:
    import time,os
    while not os.path.exists(f"results/ablation_k8_{name}/2026122400.npz"):
        time.sleep(5)
    data = measure(name)
    print(name,np.mean(data["end"]["any_goal"]),np.mean(data["end"]["correct"]),np.mean(data["response"]),flush=True)
    with open(f"diagnostic_{name}.json","w") as output:
        json.dump(data,output,indent=2)

