"""Matched transfer of the ranking and wrong-arrival losses to fixed messages."""
import jax
import jax.numpy as jnp
import optax

def objective(p,target,x,y,act,active,hit,g,goal,done,mode,predict):
    ids = jnp.arange(4)
    rows = jnp.arange(len(g))
    def views(params,features):
        return jax.vmap(lambda i:predict(params,features,jnp.full_like(g,i),mode),out_axes=1)(ids)
    reward = (hit[:,None]==ids).astype(jnp.float32)
    labels = reward+.97*(~done[:,None])*views(target,y).max(-1)
    values = views(p,x)
    actions = values[rows,goal]
    q = actions[rows,act]
    td = labels[rows,goal]
    normalize = lambda errors,mask:(errors*mask).sum()/jnp.maximum(1,mask.sum())
    base = normalize((q-td)**2,active)
    other = jnp.where(ids!=act[:,None],actions,-jnp.inf).max(1)
    margin = jax.lax.stop_gradient(jnp.clip(td-other,0,.1))
    move = jax.nn.relu(other+margin-q)**2
    word_q = values[rows,:,act]
    gap = jnp.clip(td[:,None]-labels,0,.1)
    rivals = (ids!=goal[:,None]) & (reward==0) & (gap>0)
    word = jnp.where(rivals,jax.nn.relu(word_q+gap-q[:,None])**2,0).max(1)
    rewarded = active & (hit==goal)
    weights = rewarded[:,None]*jnp.stack([margin>0,rivals.any(1)],1)
    counts = jax.nn.one_hot(goal,4).T @ weights.astype(jnp.float32)
    ranking = (weights*jnp.stack([move,word],1)/jnp.maximum(counts[goal],1)).sum(0)/jnp.maximum((counts>0).sum(0),1)
    offsets = x[:,25:].reshape(-1,4,2)
    estimate = (jax.nn.softmax(p[0][g],axis=1)[:,:,None]*offsets).sum(1)
    named = offsets[rows,g]
    aux = normalize(optax.softmax_cross_entropy_with_integer_labels(p[0][g],g)+((estimate-named)**2).mean(1),active)
    direction = offsets[rows,goal]-named
    projection = ((estimate-named-direction/2)*direction).sum(1)
    position = jax.nn.relu(projection)**2/jnp.maximum((direction**2).sum(1),1e-6)
    excess = jax.nn.relu(word_q[rows,g]-labels[rows,g])
    correction = normalize(excess**2+position/2,rewarded & (goal!=g))
    return base+.1*aux+(mode>=5)*(.25*ranking[0]+.1*ranking[1])+(mode==6)*.1*correction
