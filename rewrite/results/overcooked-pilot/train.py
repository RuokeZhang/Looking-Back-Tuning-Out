"""Paired online tabular Q-learning over verified OvercookedV2 ingredient options."""
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

deliveries = json.loads(Path("deliveries.json").read_text())
assert [row["actions"] for row in deliveries] == [[i//4,i//2%2,i%2] for i in range(8)]
outcomes = jnp.array([row["rewards"] for row in deliveries])
assert outcomes.shape==(8,4)
assert bool(jnp.all(outcomes.sum(1)==1))
orders = jnp.arange(4)

def rollout(q, words, explore, random_actions):
    count = jnp.zeros_like(words)
    code = jnp.zeros_like(words)
    states, actions = [], []
    for step in range(3):
        state = step*(step+1)//2 + count
        greedy = q[words,state].argmax(-1)
        action = jnp.where(explore[step],random_actions[step],greedy)
        states.append(state)
        actions.append(action)
        code = code*2 + action
        count += action
    return code,jnp.stack(states,1),jnp.stack(actions,1)

def train(seed,ratio,correct):
    key = jax.random.PRNGKey(seed)
    q = .001*jax.random.normal(key,(4,6,2))
    buffer = jnp.zeros((512,8),dtype=jnp.int32)
    def update(carry,step):
        q,buffer = carry
        keys = jax.random.split(jax.random.fold_in(key,step+1),5)
        goal = jax.random.randint(keys[0],(16,),0,4)
        explore = jax.random.uniform(keys[1],(3,16)) < jnp.maximum(.1,1-step/200.)
        code,states,actions = rollout(q,goal,explore,jax.random.randint(keys[2],(3,16),0,2))
        episodes = jnp.concatenate([goal[:,None],code[:,None],states,actions],1)
        buffer = jax.lax.dynamic_update_slice(buffer,episodes,((step%32)*16,0))
        batch = buffer[jax.random.randint(keys[3],(128,),0,jnp.minimum(512,(step+1)*16))]
        original,sequence = batch[:,0],batch[:,1]
        achieved = outcomes[sequence].argmax(1)
        target = jnp.where(jax.random.uniform(keys[4],(128,))<ratio,achieved,original)
        message = jnp.where(correct,target,original)
        states,actions = batch[:,2:5],batch[:,5:]
        future = q[message[:,None],states[:,1:]].max(-1)
        labels = jnp.concatenate([future,outcomes[sequence,target,None]],1)
        index = (message[:,None],states,actions)
        errors = jnp.zeros_like(q).at[index].add(labels-q[index])
        counts = jnp.zeros_like(q).at[index].add(1.)
        q = q+.15*errors/jnp.maximum(counts,1.)
        chosen,_,_ = rollout(q,orders,jnp.zeros((3,4),bool),jnp.zeros((3,4),jnp.int32))
        return (q,buffer),outcomes[chosen].argmax(-1)
    return jax.lax.scan(update,(q,buffer),jnp.arange(400))[1]

run = jax.jit(jax.vmap(train,in_axes=(0,None,None)))
records = {}
for mode,ratio,correct in [("no_her",0.,False),("standard",.8,False),("chr",.8,True),("standard_095",.95,False),("standard_099",.99,False),("standard_100",1.,False),("chr_100",1.,True)]:
    curves = np.asarray(run(jnp.arange(32)+20261226,ratio,correct))
    final = curves[:,-1,:]
    scores = (final==np.arange(4)).mean(1)
    records[mode]=dict(success=float(scores.mean()),by_seed=scores.tolist(),served_by_message=final.tolist(),
        distinct=float(np.mean([len(set(row)) for row in final])),constant=int(np.sum(final.min(1)==final.max(1))),
        independent_message=float((final[:,:,None]==np.arange(4)).mean()),accuracy_every_25=(curves[:,24::25]==np.arange(4)).mean((0,2)).tolist())
    print(mode,records[mode]["success"],records[mode]["distinct"],records[mode]["constant"])
for mode in ("no_her","chr"):
    delta = np.array(records[mode]["by_seed"])-records["standard"]["by_seed"]
    draws = np.random.default_rng(29).choice(delta,(30000,32)).mean(1)
    records[mode]["minus_standard_ci95"] = np.quantile(draws,[.025,.975]).tolist()
Path("cooking_results.json").write_text(json.dumps(records,indent=2))

