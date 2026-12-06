"""Matched contextual-bandit training on executed Habitat navigation options."""
import json
from pathlib import Path
import torch
from torch import nn

vocab = {}
def load(split):
    data = [json.loads(line) for line in open(f"nav_{split}.jsonl")]
    assert data
    if split=="train_2k":
        for row in data:
            for label in row["labels"]:
                vocab.setdefault(label,len(vocab)+1)
    labels = torch.tensor([[vocab.get(label,0) for label in row["labels"]] for row in data],device="cuda")
    distances = torch.tensor([row["lengths"] for row in data],device="cuda")
    outcomes = torch.tensor([[path["reached"] for path in row["outcomes"]] for row in data],device="cuda")
    return labels,distances,outcomes,{row["scene"] for row in data}

train,distances,reached,train_rooms = load("train_2k")
val,lengths,ends,val_rooms = load("val")
assert train_rooms.isdisjoint(val_rooms)
ids = torch.arange(3,device="cuda")
def score(actions):
    return float((ends.gather(1,actions)==ids).float().mean())
metrics = dict(train=len(train),val=len(val),train_rooms=len(train_rooms),val_rooms=len(val_rooms),
               unknown=float((val==0).float().mean()),random_walk=score(torch.full_like(val,3)),
               nearest=score(lengths.argmin(1,keepdim=True).expand_as(val)),
               uniform=float((ends[:,:3]>=0).float().mean()/3),oracle=score(ids.expand_as(val)))
print(metrics,flush=True)
class Listener(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Embedding(len(vocab)+1,16,padding_idx=0)
        self.item = nn.Embedding(len(vocab)+1,16,padding_idx=0)
        self.network = nn.Sequential(nn.Linear(33,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,objects,d):
        items = torch.cat([self.item(objects),d[:,:,None]/15],-1)
        messages = self.message(objects)
        features = torch.cat([items[:,None].expand(-1,3,-1,-1),messages[:,:,None].expand(-1,-1,3,-1)],-1)
        return self.network(features).squeeze(-1)

def fit(seed,mode):
    torch.manual_seed(seed)
    net = Listener().cuda()
    optimizer = torch.optim.Adam(net.parameters(),lr=.003)
    rows = torch.arange(128,device="cuda")
    buffer = torch.empty((64,128,4),device="cuda",dtype=torch.long)
    for step in range(400):
        with torch.no_grad():
            batch = torch.randint(len(train),(128,),device="cuda")
            goal,random_action = torch.randint(3,(2,128),device="cuda")
            greedy = net(train[batch],distances[batch])[rows,goal].argmax(1)
            action = torch.where(torch.rand(128,device="cuda")<max(.1,1-step/250),random_action,greedy)
            buffer[step%64] = torch.stack([batch,goal,action,reached[batch,action]],1)
            indices = torch.randint(min(step+1,64)*128,(128,),device="cuda")
            batch,goal,action,end = buffer.view(-1,4)[indices].T
            relabel = (end>=0)&(torch.rand(128,device="cuda")<.8)
            target = goal if mode=="no_her" else torch.where(relabel,end,goal)
            word = target if mode=="chr" else goal
        q = net(train[batch],distances[batch])[rows,word,action]
        loss = (q-(end==target).float()).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = net(val,lengths).argmax(-1)
        return dict(success=score(pred),cyclic=score(pred.roll(1,1)),parameters=sum(p.numel() for p in net.parameters()))
for seed in range(8):
    for mode in ("no_her","standard_her","chr"):
        result = fit(seed,mode)
        print(seed,mode,result,flush=True)
        metrics.setdefault(mode,[]).append(result)
    Path("nav_metrics.json").write_text(json.dumps(metrics,indent=2))

