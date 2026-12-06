import habitat_sim as hs
import time
import pathlib
root = pathlib.Path("llawco/LLawCo_partnr/data/hssd-hab")
config = hs.SimulatorConfiguration()
config.enable_physics = True
config.scene_id = "NONE"
def run():
    agent = hs.agent.AgentConfiguration()
    sensor = hs.CameraSensorSpec()
    sensor.resolution = [256, 256]
    agent.sensor_specifications = [sensor]
    with hs.Simulator(hs.Configuration(config, [agent])) as sim:
        if sim.pathfinder.is_loaded:
            state = sim.get_agent(0).get_state()
            state.position = sim.pathfinder.get_random_navigable_point()
            sim.get_agent(0).set_state(state)
        start = time.monotonic()
        for step in range(100):
            sim.step_physics(1/60)
            frame = sim.get_sensor_observations()[sensor.uuid]
        print(config.scene_id, frame.shape, frame.std(), time.monotonic()-start, flush=True)
run()
import gzip, json
config.scene_dataset_config_file = str(next(root.glob("*.scene_dataset_config.json")))
with gzip.open(root.parent / "datasets/partnr_episodes/v0_0/train_2k.json.gz") as source:
    episodes = json.load(source)["episodes"]
scenes = list(dict.fromkeys(e["scene_id"] for e in episodes))[:20]
for scene in scenes:
    config.scene_id = scene
    assert (root / "stages" / (scene + ".glb")).stat().st_size > 512
    run()
print("Completed",len(scenes),"scene checks")
