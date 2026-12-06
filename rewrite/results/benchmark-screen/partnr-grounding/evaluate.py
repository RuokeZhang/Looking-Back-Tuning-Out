from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
import habitat_sim
from hydra import initialize_config_dir,compose
from habitat_llm.agent.env import EnvironmentInterface, register_actions, register_measures, register_sensors, remove_visual_sensors, CollaborationDatasetV0
from habitat_llm.utils import setup_config
from habitat_llm.tools.general.talk_skill import TalkSkill,TALK_SEP_TOKEN
import ast
source = Path("habitat_llm/planner/roco_planner_comm.py").read_text()
parser = next(node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.FunctionDef) and node.name=="parse_speech")
exec(compile(ast.Module(body=[parser], type_ignores=[]), "roco_parser", "exec"))
print(torch.__version__,habitat_sim.__version__)
with initialize_config_dir(version_base=None,config_dir=str(Path("habitat_llm/conf").resolve())):
    config = compose(config_name="examples/planner_multi_agent_demo_config",overrides=[
        "device=cpu","habitat.dataset.data_path=data/datasets/partnr_episodes/v0_0/val.json.gz",
        "habitat.environment.iterator_options.shuffle=False","evaluation.save_video=False","++evaluation.log_data=False"])
config = setup_config(config,29)
remove_visual_sensors(config)
register_sensors(config)
register_actions(config)
register_measures(config)
dataset = CollaborationDatasetV0(config.habitat.dataset)
from habitat_llm.utils.sim import init_agents
import os
root=Path(os.environ['ROOT'])/'grounding'
plans=json.load(open(root/'plans12.json'))['plans']
episodes=[e for e in dataset.episodes if e.episode_id in plans][:12]
assert len(episodes)==12
env=EnvironmentInterface(config,dataset=CollaborationDatasetV0(config.habitat.dataset,episodes=episodes))
talk=TalkSkill({'name':'Talk','description':'Assign moves'})
results=[]
try:
    for index,episode in enumerate(episodes):
        if index: env.reset_environment(episode_id=episode.episode_id)
        assert env.env.env.env._env.current_episode.episode_id==episode.episode_id
        agents=init_agents(config.evaluation.agents,env)
        graph=env.full_world_graph
        tasks=[[],[]]
        for obj in sorted(graph.get_all_objects(),key=lambda n:n.name):
            choice=plans[episode.episode_id].get(obj.name.rsplit('_',1)[0],'skip')
            if choice=='skip': continue
            relation,category=choice.split(' ',1)
            targets=sorted(n.name for n in graph.get_all_furnitures() if n.name.rsplit('_',1)[0]==category)
            if targets:
                tasks[sum(map(len,tasks))%2].append(f'{obj.name}, {relation}, {targets[0]}, None, None')
        packet,_=talk.process_high_level_action('agent_1'+TALK_SEP_TOKEN+json.dumps(tasks[0]),{})
        reader=SimpleNamespace(agents=[SimpleNamespace(uid=0)],speech_events_history=[])
        parse_speech(reader,{'events':[np.array(list(map(ord,packet['source']+TALK_SEP_TOKEN+packet['content'])))],'step':0})
        tasks[0]=json.loads(reader.speech_events_history[0]['content'])
        print('EXEC',episode.episode_id,episode.instruction,tasks,flush=True)
        obs=env.get_observations()
        replies=[]
        for step in range(750):
            actions={}
            for uid,queue in enumerate(tasks):
                if not queue: continue
                prefix=f'agent_{uid}_'
                batch={k[len(prefix):]:v for k,v in obs.items() if k.startswith(prefix)}
                action,response=agents[uid].process_high_level_action('Rearrange',queue[0],batch)
                if action is not None: actions[uid]=action
                if response: replies.append([uid,queue.pop(0),response])
            if not actions: actions={0:np.zeros(env.action_space.shape,dtype=np.float32)}
            raw,_,done,info=env.step(actions)
            obs=env.parse_observations(raw)
            if done or not any(tasks): break
        result=dict(id=episode.episode_id,steps=step+1,success=float(info['task_state_success']),completion=float(info['task_percent_complete']),replies=replies)
        print('RESULT',result,flush=True)
        results.append(result)
        json.dump(results,open(root/'execution.json','w'),indent=2)
finally:
    env.env.close()
