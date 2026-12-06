import time, json, gymnasium as gym, minigrid
from minigrid.utils.baby_ai_bot import BabyAIBot
from minigrid.envs.babyai.core.verifier import GoToInstr, ObjDesc

start = time.monotonic()
records = []
for seed in range(1200, 1264):
    for mode in ['true','blind','wrong']:
        world = gym.make('BabyAI-GoTo-v0').unwrapped
        policy = gym.make('BabyAI-GoTo-v0').unwrapped
        world.reset(seed=seed)
        policy.reset(seed=seed)
        labels = sorted(set((obj.type,obj.color) for obj in policy.grid.grid if obj and obj.type in ('key','ball','box')))
        target = (world.instrs.desc.type,world.instrs.desc.color)
        if mode != 'true':
            label = next(item for item in labels if mode=='blind' or item!=target)
            policy.instrs = GoToInstr(ObjDesc(*label))
            policy.instrs.reset_verifier(policy)
            policy.mission = policy.instrs.surface(policy)
        bot = BabyAIBot(policy)
        action = None
        for step in range(96):
            action = bot.replan(action)
            _,reward,done,trunc,_ = world.step(action)
            _,other,stop,limit,_ = policy.step(action)
            assert tuple(world.agent_pos)==tuple(policy.agent_pos) and world.agent_dir==policy.agent_dir
            if done or trunc or stop or limit:
                break
        records.append(dict(seed=seed,mode=mode,mission=world.mission,used=policy.mission,steps=step+1,success=int(reward>0),alternate=int(other>0),choices=len(labels)))
        world.close()
        policy.close()
    if seed%8==0: print(seed,time.monotonic()-start)
json.dump(dict(seconds=time.monotonic()-start,records=records),open('baby_screen.json','w'),indent=2)
for mode in ['true','blind','wrong']:
    rows=[r for r in records if r['mode']==mode]
    print(mode,sum(r['success'] for r in rows),sum(r['alternate'] for r in rows),len(rows))
