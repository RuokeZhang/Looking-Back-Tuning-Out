"""Sparse private-goal grid control on Moving AI maps, not official MAPF scores."""
import sys
import collections
import json
from pathlib import Path
import random
import zipfile
import jax
import jax.numpy as jnp
import numpy as np

maps = ["maze-32-32-2","maze-32-32-4","room-32-32-4","room-64-64-8",
        "warehouse-10-20-10-2-1","warehouse-10-20-10-2-2"]
mini = "--mini" in sys.argv
if mini:
    maps = ["MiniGrid-FourRooms-v0","MiniGrid-MultiRoom-N6-v0"]
hard = "--hard" in sys.argv
horizon = 32 if hard else 24
capacity = 1+2*horizon*(horizon+1)
def build(name, seed):
    rng = random.Random(seed)
    if mini:
        rows = json.loads(Path(name+".json").read_text())[str(seed)]
    else:
        with zipfile.ZipFile("maps/mapf-map.zip") as archive:
            rows = archive.read(name+".map").decode().splitlines()[4:]
    free = {(r,c) for r,row in enumerate(rows) for c,cell in enumerate(row) if cell=="."}
    def neighbors(point):
        r,c = point
        return [(r+1,c),(r-1,c),(r,c+1),(r,c-1)]
    def bfs(start,blocked):
        distances = {start:0}
        queue = collections.deque([start])
        while queue:
            point = queue.popleft()
            if distances[point]>=horizon:
                continue
            for other in neighbors(point):
                if other in free and other not in distances:
                    distances[other] = distances[point]+1
                    if other not in blocked:
                        queue.append(other)
        return distances
    starts = sorted(free)
    for _ in range(500):
        start = rng.choice(starts)
        distances = bfs(start,[])
        radii = [6,10,14,18] if hard else [4,6,8,10]
        if max(distances.values())<max(radii):
            continue
        goals = [rng.choice([p for p,d in distances.items() if d==radius]) for radius in radii]
        reachable = bfs(start,goals)
        if all(reachable.get(p)==d for p,d in zip(goals,radii)):
            break
    else:
        raise ValueError(name)
    rng.shuffle(goals)
    index = {point:i for i,point in enumerate(distances)}
    transitions = np.zeros((capacity,4),np.int32)
    for point,i in index.items():
        transitions[i] = [index.get(other,i) for other in neighbors(point)]
    return transitions,np.array([index[g] for g in goals],np.int32),dict(start=start,goals=goals)

def train(seed,transitions,goals,mode):
    key = jax.random.PRNGKey(seed)
    q = jax.random.uniform(key,(4,capacity,4),maxval=.001)
    def play(q,words,epsilon,key):
        def move(carry,step):
            position,hit = carry
            action_key,choice_key = jax.random.split(jax.random.fold_in(key,step))
            greedy = q[words,position].argmax(1)
            action = jnp.where(jax.random.uniform(choice_key,words.shape)<epsilon,
                               jax.random.randint(action_key,words.shape,0,4),greedy)
            dest = transitions[position,action]
            at_goal = dest[:,None]==goals
            active = hit<0
            hit = jnp.where(active & at_goal.any(1),at_goal.argmax(1),hit)
            return (dest,hit),jnp.stack([position,action,dest,active.astype(jnp.int32),hit],1)
        empty = jnp.zeros_like(words)
        (_,end),steps = jax.lax.scan(move,(empty,empty-1),jnp.arange(horizon))
        return end,steps
    def update(carry,step):
        q,buffer = carry
        keys = jax.random.split(jax.random.fold_in(key,step+1),4)
        words = jax.random.randint(keys[0],(32,),0,4)
        end,path = play(q,words,jnp.maximum(.15,1-step/600.),keys[1])
        episodes = jnp.concatenate([path,jnp.broadcast_to(jnp.stack([words,end],1),(horizon,32,2))],2)
        buffer = buffer.at[step%16].set(episodes)
        sample = jax.random.randint(keys[2],(1024,),0,jnp.minimum(step+1,16)*horizon*32)
        pos,act,dest,active,hit,original,final = buffer.reshape(-1,7)[sample].T
        relabel = (mode!=0)&(final>=0)&(jax.random.uniform(keys[3],(1024,))<.8)
        goal = jnp.where(relabel,final,original)
        message = jnp.where(mode==2,goal,original)
        done = (hit>=0)|((sample//32)%horizon==horizon-1)
        target = (hit==goal).astype(jnp.float32)+.97*(~done)*q[message,dest].max(1)
        index = (message,pos,act)
        change = jnp.zeros_like(q).at[index].add(active*(target-q[index]))
        counts = jnp.zeros_like(q).at[index].add(active)
        q = q+.35*change/jnp.maximum(counts,1)
        return (q,buffer),None
    initial = (q,jnp.zeros((16,horizon,32,7),jnp.int32))
    (q,_),_ = jax.lax.scan(update,initial,jnp.arange(1000))
    return play(q,jnp.arange(4),0.,key)[0]

run = jax.jit(jax.vmap(train,in_axes=(0,0,0,None)))
seeds = np.arange(20261300,20261332,dtype=np.int32)
results = {}
for name in maps:
    transitions,goals,layouts = zip(*(build(name,int(seed)) for seed in seeds))
    result = {"layouts":layouts}
    for mode,label in enumerate(["no_her","standard","chr"]):
        end = np.asarray(run(seeds,np.stack(transitions),np.stack(goals),mode))
        success = (end==np.arange(4)).mean(1)
        result[label] = dict(success=float(success.mean()),any_goal=float((end>=0).mean()),
            independent_message=float((end>=0).mean()/4),
            constant=int(((end[:,0]>=0)&(end.min(1)==end.max(1))).sum()),
            by_seed=success.tolist(),reached=end.tolist())
        print(name,label,success.mean(),(end>=0).mean(),result[label]["constant"],flush=True)
    results[name]=result
    Path("hard_results.json" if hard else "mini_results.json" if mini else "grid_results.json").write_text(json.dumps(results,indent=2))

