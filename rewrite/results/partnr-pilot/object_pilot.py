"""One-step object selection on PARTNR scenes. Messages and behavior are synthetic."""
import csv, gzip, json, random
from pathlib import Path
import torch
from torch import nn
from habitat_llm.tools.general.talk_skill import TalkSkill, TALK_SEP_TOKEN

root = Path("llawco/LLawCo_partnr/data")
categories = dict(csv.reader(open(root / "hssd-hab/metadata/object_categories_filtered.csv")))
talk = TalkSkill({"name": "Talk", "description": "Send a requested object category"})
vocab = {}
def load(split):
    with gzip.open(root / f"datasets/partnr_episodes/v0_0/{split}.json.gz") as source:
        episodes = json.load(source)["episodes"]
    scenes, labels, points = set(), [], []
    rng = random.Random(42)
    for episode in episodes:
        if split == "val" and episode["scene_id"] in train_scenes:
            continue
        objects = [(categories.get(name.split(".object_config")[0]), [pose[i][3] for i in (0,2)]) for name,pose in episode["rigid_objs"]]
        names = [name for name,_ in objects]
        valid = [(name,point) for name,point in objects if name and names.count(name)==1 and (split=="train_2k" or name in vocab)]
        if len(valid)<3:
            continue
        selected = rng.sample(valid,3)
        scenes.add(episode["scene_id"])
        messages = [talk.process_high_level_action("0"+TALK_SEP_TOKEN+name,{})[0]["content"] for name,_ in selected]
        labels.append([vocab.setdefault(name,len(vocab)) for name in messages])
        points.append([point for _,point in selected])
    positions = torch.tensor(points,device="cuda",dtype=torch.float32)
    print(split,len(labels),len(scenes),len(vocab),flush=True)
    return scenes, torch.tensor(labels,device="cuda"), (positions-positions.mean(1,keepdim=True))/5

train_scenes,train,coords = load("train_2k")
val_scenes,val,locations = load("val")
assert train_scenes.isdisjoint(val_scenes)
class Listener(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(len(vocab),16)
        self.objects = nn.Embedding(len(vocab),16)
        self.encoder = nn.Sequential(nn.Linear(34,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.q = nn.Linear(32,1)
        self.offset = nn.Linear(32,2)
    def forward(self,labels,positions):
        words = self.words(labels)[:,:,None,:].expand(-1,-1,3,-1)
        objects = torch.cat([self.objects(labels),positions],-1)[:,None].expand(-1,3,-1,-1)
        hidden = self.encoder(torch.cat([words,objects],-1))
        return self.q(hidden).squeeze(-1),self.offset(hidden.mean(2))

def fit(seed,mode):
    torch.manual_seed(seed)
    net = Listener().cuda()
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    rows = torch.arange(256,device="cuda")
    ids = torch.arange(3,device="cuda")
    for step in range(300):
        batch = torch.randint(len(train),(256,),device="cuda")
        original,action = torch.randint(3,(2,256),device="cuda")
        goal = torch.where(torch.rand(256,device="cuda")<.8,action,original)
        positions = coords[batch]
        q,offset = net(train[batch],positions)
        chosen = q[rows,goal,action]
        success = (goal==action).float()
        loss = (chosen-success).square().mean()+.1*(offset[rows,goal]-positions[rows,goal]).square().mean()
        if mode!="chr":
            other = ids[None,:]!=goal[:,None]
            rival_action = q[rows,goal].masked_fill(~other,-torch.inf).amax(1)
            rival_message = q[rows,:,action].masked_fill(~other,-torch.inf).amax(1)
            for rival,weight in [(rival_action,.25),(rival_message,.1)]:
                margin = (1-rival.detach()).clamp(0,.1) if weight==.25 else .1
                loss = loss+weight*(success*(rival+margin-chosen).relu().square()).sum()/success.sum().clamp_min(1)
        if mode in ("value","both"):
            wrong = success*(goal!=original)
            error = q[rows,original,action].relu().square()
            if mode=="both":
                start = positions[rows,original]
                direction = positions[rows,goal]-start
                projection = ((offset[rows,original]-start-direction/2)*direction).sum(1)
                error = error+.5*projection.relu().square()/direction.square().sum(1).clamp_min(1e-6)
            loss = loss+.1*(wrong*error).sum()/wrong.sum().clamp_min(1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predicted = net(val,locations)[0].argmax(-1)
        return (predicted==ids).float().mean().item(), (predicted.roll(1,1)==ids).float().mean().item()

results = {}
for seed in range(8):
    for mode in ("chr","ranking","value","both"):
        scores = fit(seed,mode)
        results.setdefault(mode,[]).append(scores)
        print(seed,mode,scores,flush=True)
    Path("object_pilot.json").write_text(json.dumps(results,indent=2))

