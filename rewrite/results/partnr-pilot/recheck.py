import habitat_sim as hs
import numpy as np
config = hs.SimulatorConfiguration()
config.scene_dataset_config_file = "llawco/LLawCo_partnr/data/hssd-hab/hssd-hab-partnr.scene_dataset_config.json"
config.scene_id = "102816216"
config.enable_physics = True
agent = hs.agent.AgentConfiguration()
sensor = hs.CameraSensorSpec()
sensor.resolution = [256,256]
agent.sensor_specifications = [sensor]
with hs.Simulator(hs.Configuration(config,[agent])) as sim:
    settings = hs.NavMeshSettings()
    settings.set_defaults()
    settings.include_static_objects = True
    assert sim.recompute_navmesh(sim.pathfinder, settings)
    sim.pathfinder.seed(29)
    for index in range(10):
        state = sim.get_agent(0).get_state()
        state.position = sim.pathfinder.get_random_navigable_point()
        sim.get_agent(0).set_state(state)
        rgb = sim.get_sensor_observations()[sensor.uuid][:,:,:3]
        variation = np.std(rgb.astype(float),axis=(0,1)).mean()
        print(config.scene_id,index,variation)
        if variation>2:
            break
    assert variation>2
