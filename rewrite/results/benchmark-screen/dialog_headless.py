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
    config = compose(config_name="baselines/decentralized_zero_shot_react_summary_comm",overrides=[
        "++habitat.simulator.habitat_sim_v0.create_renderer=False","++habitat.simulator.habitat_sim_v0.requires_textures=False","device=cpu","habitat.dataset.data_path=data/datasets/partnr_episodes/v0_0/train_2k.json.gz",
        "habitat.environment.iterator_options.shuffle=False","evaluation.save_video=False","evaluation.log_data=False"])
config = setup_config(config,29)
remove_visual_sensors(config)
register_sensors(config)
register_actions(config)
register_measures(config)
dataset = CollaborationDatasetV0(config.habitat.dataset)
episode = dataset.episodes[0]
print("Task",episode.episode_id,episode.instruction)
env = EnvironmentInterface(config,dataset=CollaborationDatasetV0(config.habitat.dataset,episodes=[episode]))
talk = TalkSkill({"name":"Talk","description":"Transmit a request"})
try:
    assert len(env.sim.agents_mgr)==2
    for source,content in [(1,episode.instruction),(0,"I will start with the first item.")]:
        action,_ = talk.process_high_level_action(f"agent_{source}"+TALK_SEP_TOKEN+content,{})
        obs,reward,done,info = env.step({source:np.zeros(env.action_space.shape,dtype=np.float32)})
        packet = np.array([ord(c) for c in action["source"]+TALK_SEP_TOKEN+action["content"]])
        for receiver in range(2):
            reader = SimpleNamespace(agents=[SimpleNamespace(uid=receiver)],speech_events_history=[])
            parse_speech(reader,{"events":[packet],"step":info.get("num_steps",0)})
            assert len(reader.speech_events_history)==int(receiver!=source)
            if receiver!=source:
                assert reader.speech_events_history[0]["content"]==content
        print("Message delivered",source,info.get("num_steps"),list(info))
    print("DIALOG_BRIDGE_OK")
finally:
    env.env.close()
