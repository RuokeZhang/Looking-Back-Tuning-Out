"""Run shared low-level Habitat navigation options, scoring only the final pose."""
import csv, gzip, itertools, json, random, sys
from pathlib import Path
import habitat_sim as hs
import numpy as np

root = Path("llawco/LLawCo_partnr/data")
categories = dict(csv.reader(open(root / "hssd-hab/metadata/object_categories_filtered.csv")))
def episodes(split):
    with gzip.open(root / f"datasets/partnr_episodes/v0_0/{split}.json.gz") as source:
        return json.load(source)["episodes"]

def distance(start, end):
    path = hs.ShortestPath()
    path.requested_start, path.requested_end = start, end
    return float(path.geodesic_distance) if finder.find_path(path) else float("inf")

def trial(episode):
    objects = [(categories.get(name.split(".object_config")[0]),np.array(pose)[:3,3]) for name,pose in episode["rigid_objs"]]
    names = [name for name,_ in objects]
    candidates = []
    for name,point in objects:
        if not name or names.count(name)!=1:
            continue
        target = np.array(finder.snap_point(point), dtype=np.float32)
        if np.isfinite(target).all() and np.linalg.norm(target-point)<=1.8:
            candidates.append((name,target))
    rng.shuffle(candidates)
    for triple in itertools.combinations(candidates,3):
        if all(np.linalg.norm(a[1]-b[1])>1.6 for a,b in itertools.combinations(triple,2)):
            break
    else:
        return
    labels, goals = zip(*triple)
    for _ in range(40):
        start = np.array(finder.get_random_navigable_point(), dtype=np.float32)
        lengths = [distance(start,g) for g in goals]
        if min(lengths)>=2 and max(lengths)<=15:
            break
    else:
        return
    outcomes = []
    for choice in range(4):
        state = hs.AgentState()
        state.position = start
        agent.set_state(state)
        follower.reset()
        travel = 0.
        current = start.copy()
        count = 0
        for _ in range(100):
            if choice==3:
                action = rng.choice(["turn_left","turn_right","move_forward"])
            else:
                try:
                    action = follower.next_action_along(goals[choice])
                except hs.errors.GreedyFollowerError:
                    break
            if action is None:
                break
            sim.step(action)
            count += 1
            position = np.array(agent.get_state().position, dtype=np.float32)
            travel += float(np.linalg.norm(position-current))
            current = position
        remaining = [distance(current,g) for g in goals]
        reached = int(np.argmin(remaining)) if min(remaining)<=.75 else -1
        outcomes.append(dict(reached=reached,steps=count,travel=travel))
    return dict(scene=scene,episode=episode["episode_id"],labels=labels,lengths=lengths,
                offsets=(np.stack(goals)-start).tolist(),outcomes=outcomes)

split = sys.argv[1]
train = episodes("train_2k")
train_scenes = {e["scene_id"] for e in train}
data = train if split=="train_2k" else [e for e in episodes("val") if e["scene_id"] not in train_scenes]
config = hs.SimulatorConfiguration()
config.scene_dataset_config_file = str(root/"hssd-hab/hssd-hab-partnr.scene_dataset_config.json")
config.enable_physics = True
config.create_renderer = False
agent_config = hs.agent.AgentConfiguration()
agent_config.sensor_specifications = []
settings = hs.NavMeshSettings()
settings.set_defaults()
settings.include_static_objects = True
with open(f"nav_{split}.jsonl","w") as output:
    for scene in sorted({e["scene_id"] for e in data}):
        config.scene_id = scene
        rng = random.Random(scene)
        subset = [e for e in data if e["scene_id"]==scene]
        with hs.Simulator(hs.Configuration(config,[agent_config])) as sim:
            assert sim.recompute_navmesh(sim.pathfinder,settings)
            finder = sim.pathfinder
            finder.seed(29)
            agent = sim.get_agent(0)
            follower = sim.make_greedy_follower(goal_radius=.5)
            count = 0
            for episode in subset:
                result = trial(episode)
                if result:
                    print(json.dumps(result),file=output,flush=True)
                    count += 1
            print(split,scene,count,len(subset),flush=True)

