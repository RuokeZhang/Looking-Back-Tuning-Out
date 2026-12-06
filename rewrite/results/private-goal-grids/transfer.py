"""Local navigation with learned word grounding on held-out Moving AI maps."""
from collections import deque
import sys
from r29 import objective
followup = "--r29" in sys.argv
import json
from pathlib import Path
import random
import zipfile
import jax
import jax.numpy as jnp
import numpy as np
import optax

train_maps = ["maze-32-32-2","room-32-32-4","warehouse-10-20-10-2-1","random-32-32-10"]
test_maps = ["maze-128-128-2","room-64-64-8","warehouse-20-40-10-2-2","random-64-64-20"]
horizon = 32
directions = [(1,0),(-1,0),(0,1),(0,-1)]
def generate(name,seed,count):
    rng = random.Random(seed)
    with zipfile.ZipFile("maps/mapf-map.zip") as archive:
        rows = archive.read(name+".map").decode().splitlines()[4:]
    floor = np.zeros((170,350),bool)
    for i,row in enumerate(rows):
        for j,tile in enumerate(row):
            floor[i+3,j+3] = tile=="."
    cells = list(zip(*np.where(floor)))
    tasks = []
    for _ in range(10000):
        start = rng.choice(cells)
        distances = {start:0}
        queue = deque([start])
        by_depth = {depth:[] for depth in [5,8,11,14]}
        while queue:
            point = queue.popleft()
            depth = distances[point]
            if depth in by_depth:
                by_depth[depth].append(point)
            if depth==14:
                continue
            for dr,dc in directions:
                other = (point[0]+dr,point[1]+dc)
                if floor[other] and other not in distances:
                    distances[other]=depth+1
                    queue.append(other)
        if not all(by_depth.values()):
            continue
        goals = [rng.choice(options) for options in by_depth.values()]
        # Require a shortest path to each goal that does not cross another terminal.
        valid = {start}
        for point,depth in distances.items():
            if any((point[0]+dr,point[1]+dc) in valid and distances[(point[0]+dr,point[1]+dc)]==depth-1 for dr,dc in directions):
                if point not in goals:
                    valid.add(point)
        if not all(any((p[0]+dr,p[1]+dc) in valid and distances[(p[0]+dr,p[1]+dc)]==distances[p]-1 for dr,dc in directions) for p in goals):
            continue
        rng.shuffle(goals)
        tasks.append([start]+goals)
        if len(tasks)==count:
            break
    assert len(tasks)==count
    return floor,np.array(tasks,np.int32)

def create(names,seed,count):
    floors,tasks = zip(*(generate(name,seed+i,count) for i,name in enumerate(names)))
    return jnp.array(np.stack(floors)),jnp.array(np.stack(tasks))
train_floor,train_tasks = create(train_maps,110,512)
test_floor,test_tasks = create(test_maps,210,64)
print("layouts ready",train_tasks.shape,test_tasks.shape,flush=True)
patch = jnp.array([(i,j) for i in range(-2,3) for j in range(-2,3)])
moves = jnp.array(directions)
optimizer = optax.adam(.001)

def features(floor,scene,pos,goals):
    cells = pos[:,None,:]+patch
    local = floor[scene[:,None],cells[:,:,0],cells[:,:,1]]
    offsets = (goals-pos[:,None,:]).reshape(len(pos),8)
    return jnp.concatenate([local.astype(jnp.float32),offsets/12.],1)

def predict(params,x,words,mode):
    lookup,w,b,v,c = params
    attention = jax.nn.softmax(lookup[words],axis=1)
    attention = jnp.where(mode==3,jax.nn.one_hot(words,4),attention)
    relative = (x[:,25:].reshape(-1,4,2)*attention[:,:,None]).sum(1)
    inputs = jnp.concatenate([x[:,:25],relative,jnp.sign(relative)],1)
    return jax.nn.relu(inputs@w+b)@v+c

def play(params,mode,key,floor,scene,layouts,original,epsilon):
    goals = layouts[:,1:]
    def step(carry,t):
        pos,end = carry
        x = features(floor,scene,pos,goals)
        greedy = predict(params,x,original,mode).argmax(1)
        k1,k2 = jax.random.split(jax.random.fold_in(key,t))
        act = jnp.where(jax.random.uniform(k1,original.shape)<epsilon,jax.random.randint(k2,original.shape,0,4),greedy)
        candidate = pos+moves[act]
        valid = floor[scene,candidate[:,0],candidate[:,1]]
        dest = jnp.where((valid & (end<0))[:,None],candidate,pos)
        hits = (dest[:,None,:]==goals).all(2)
        reached = jnp.where(hits.any(1),hits.argmax(1),end)
        return (dest,reached),(x,act,end<0,reached)
    (last,end),(x,act,active,hit) = jax.lax.scan(step,(layouts[:,0],-jnp.ones_like(original)),jnp.arange(horizon))
    after = jnp.concatenate([x[1:],features(floor,scene,last,goals)[None]],0)
    return end,(x,after,act,active,hit,jnp.broadcast_to(original,act.shape),jnp.broadcast_to(end,act.shape))

def train(seed,mode):
    key = jax.random.PRNGKey(seed)
    a,b,c = jax.random.split(key,3)
    params = (jax.random.normal(a,(4,4))*.1,jax.random.normal(b,(29,64))*.18,jnp.zeros(64),jax.random.normal(c,(64,4))*.05,jnp.zeros(4))
    def collect(params,t):
        batch_key = jax.random.fold_in(key,t)
        ks = jax.random.split(batch_key,4)
        scene,idx,goal = [jax.random.randint(k,(64,),0,n) for k,n in zip(ks,[4,512,4])]
        return play(params,mode,ks[3],train_floor,scene,train_tasks[scene,idx],goal,jnp.maximum(.15,1-t/500.))[1]
    buffer = jax.tree.map(lambda x:jnp.zeros((16,)+x.shape,x.dtype),collect(params,0))
    def iteration(carry,t):
        params,target,opt,buffer = carry
        block = collect(params,t)
        buffer = jax.tree.map(lambda data,x:data.at[t%16].set(x),buffer,block)
        def update(carry,i):
            params,target,opt = carry
            k1,k2 = jax.random.split(jax.random.fold_in(key,100000+t*8+i))
            index = jax.random.randint(k1,(512,),0,jnp.minimum(t+1,16)*horizon*64)
            x,y,act,active,hit,g,end = jax.tree.map(lambda data:data.reshape((-1,)+data.shape[3:])[index],buffer)
            relabel = ((mode==1)|(mode==2)|(mode>=4)) & (end>=0) & (jax.random.uniform(k2,g.shape)<.8)
            goal = jnp.where(relabel,end,g)
            words = jnp.where((mode==2)|(mode>=4),goal,g)
            done = (hit>=0)|((index//64)%horizon==horizon-1)
            label = (hit==goal).astype(jnp.float32)+.97*(~done)*predict(target,y,words,mode).max(1)
            def loss(p):
                if followup:
                    return objective(p,target,x,y,act,active,hit,g,goal,done,mode,predict)
                values = predict(p,x,words,mode)[jnp.arange(len(act)),act]
                return (active*(values-label)**2).sum()/jnp.maximum(1,active.sum())
            updates,opt = optimizer.update(jax.grad(loss)(params),opt)
            params = optax.apply_updates(params,updates)
            return (params,optax.incremental_update(params,target,.02),opt),None
        (params,target,opt),_ = jax.lax.scan(update,(params,target,opt),jnp.arange(8))
        return (params,target,opt,buffer),None
    (params,_,_,_),_ = jax.lax.scan(iteration,(params,params,optimizer.init(params),buffer),jnp.arange(800))
    scene,idx,words = jnp.indices((4,64,4)).reshape(3,-1)
    end,_ = play(params,mode,key,test_floor,scene,test_tasks[scene,idx],words,0.)
    return end.reshape(4,64,4),jax.nn.softmax(params[0],axis=1)
run = jax.jit(jax.vmap(train,in_axes=(0,None)))
results = dict(train=train_maps,test=test_maps)
modes = enumerate(["aux","aux_rank","aux_rank_correction"],4) if followup else enumerate(["no_her","standard","chr","decoded_no_her"])
for mode,name in modes:
    end,attention = jax.device_get(run(jnp.arange(8)+7310,mode))
    success = (end==np.arange(4)).mean((2,3))
    arrival = (end>=0).mean((2,3))
    results[name]=dict(success=success.tolist(),arrival=arrival.tolist(),independent=(arrival/4).tolist(),attention=attention.tolist())
    print(name,success.mean(),arrival.mean(),success.mean(0),flush=True)
    Path("r29_results.json" if followup else "transfer_results.json").write_text(json.dumps(results,indent=2))

