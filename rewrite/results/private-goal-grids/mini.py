"""Generate new layouts per seed using MiniGrid. Treat doors as open corridors."""
import json
import gymnasium as gym
import minigrid

for name in ["MiniGrid-FourRooms-v0","MiniGrid-MultiRoom-N6-v0"]:
    env = gym.make(name)
    layouts = {}
    for seed in range(20261300,20261332):
        env.reset(seed=seed)
        grid = env.unwrapped.grid
        def tile(x,y):
            obj = grid.get(x,y)
            return "." if obj is None or obj.type in ("door","goal") else "@"
        layouts[str(seed)] = ["".join(tile(x,y) for x in range(grid.width)) for y in range(grid.height)]
    env.close()
    with open(name+".json","w") as output:
        json.dump(layouts,output)
