"""Validate a fixed delivery program for every ingredient sequence and private order."""
import itertools
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.overcooked_v2 import OvercookedV2
from jaxmarl.environments.overcooked_v2.common import DynamicObject, OvercookedActionsEnum as A
from jaxmarl.environments.overcooked_v2.settings import DELIVERY_REWARD

env = OvercookedV2(layout="cramped_room_v2", max_steps=100)
key = jax.random.PRNGKey(29)
_, initial = env.reset(key)
print("positions",initial.agents.pos,"recipes",env.possible_recipes)
left, right, up, down, use, wait = A.left, A.right, A.up, A.down, A.interact, A.stay
def program(bits):
    moves = [(right,down)]
    for bit in bits:
        side, back = (right,left) if bit else (left,right)
        moves.extend((action,wait) for action in [side,side,use,back,up,use])
    moves.append((left,wait))
    moves.extend([(wait,wait)]*20)
    moves.extend((wait,action) for action in [left,left,down,use,right,up,up,use,right,down,down,use])
    return moves

@jax.jit
def execute(order, moves):
    def advance(state, pair):
        _, state, reward, _, _ = env.step_env(key,state,{"agent_0":pair[0],"agent_1":pair[1]})
        return state,(reward["agent_0"],state.agents.inventory,state.grid[:,:,1],state.agents.pos.x,state.agents.pos.y)
    return jax.lax.scan(advance,initial.replace(recipe=order),moves)[1]

records = []
for bits in itertools.product(range(2),repeat=3):
    rewards = []
    reference = None
    for goal in range(4):
        recipe = DynamicObject.get_recipe_encoding(jnp.array([0]*(3-goal)+[1]*goal))
        reward,*trajectory = jax.device_get(execute(recipe,jnp.array(program(bits),dtype=jnp.int32)))
        if reference is not None:
            for actual,expected in zip(trajectory,reference):
                np.testing.assert_array_equal(actual,expected)
        reference = trajectory
        rewards.append(float(reward.sum()/DELIVERY_REWARD))
    print(bits,rewards)
    if rewards != [float(sum(bits)==goal) for goal in range(4)]:
        print("inventory",trajectory[0].T,"x",trajectory[2].T,"y",trajectory[3].T)
        raise ValueError("Unexpected delivery outcome")
    records.append(dict(actions=bits,rewards=rewards))
Path("deliveries.json").write_text(json.dumps(records,indent=2))

