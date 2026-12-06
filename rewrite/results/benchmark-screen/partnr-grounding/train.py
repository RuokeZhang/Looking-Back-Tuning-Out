import csv,gzip,json,re,time
from pathlib import Path
from collections import Counter
import torch
from torch import nn
torch.manual_seed(42)
torch.set_num_threads(6)
root=Path('llawco/LLawCo_partnr/data')
objects=dict(csv.reader(open(root/'hssd-hab/metadata/object_categories_filtered.csv')))
furniture={r['id']:r['main_category'] for r in csv.DictReader(open(root/'hssd-hab/metadata/fpmodels-with-decomposed.csv'))}
def category(handle,table):
    return table.get(handle.split(':')[0].removesuffix('_'))
def load(split):
    with gzip.open(root/f'datasets/partnr_episodes/v0_0/{split}.json.gz') as f:
        episodes=json.load(f)['episodes']
    rows=[]
    for e in episodes:
        labels={}
        for prop in e['evaluation_propositions']:
            relation={'is_on_top':'on','is_inside':'within'}.get(prop['function_name'])
            if not relation: break
            args=prop['args']
            destinations={category(h,furniture) for h in args['receptacle_handles']}
            if len(destinations)!=1 or not all(destinations): break
            for handle in args['object_handles']:
                name=category(handle,objects)
                labels.setdefault(name,set()).add(relation+' '+next(iter(destinations)))
        else:
            if not labels or None in labels or any(len(v)>1 for v in labels.values()): continue
            candidates=sorted({objects.get(x.split('.object_config')[0],'') for x,_ in e['rigid_objs']}-{''})
            if not set(labels)<=set(candidates): continue
            rows.append((e['scene_id'],e['episode_id'],e['instruction'],{name:next(iter(labels.get(name,{'skip'}))) for name in candidates}))
    print(split,len(episodes),len(rows),flush=True)
    return rows
val=load('val')
held={r[0] for r in val}
train=[r for r in load('train') if r[0] not in held]
def tokens(x): return re.findall('[a-z0-9]+',x.lower())
words=Counter(w for _,_,s,d in train for w in tokens(s+' '+' '.join(d)))
vocab={w:i+3 for i,w in enumerate(sorted(words))}
classes=['skip']+sorted({v for *_,d in train for v in d.values()}-{'skip'})
def encode(rows):
    inputs,targets,ids=[],[],[]
    for scene,episode,s,d in rows:
        for name,label in d.items():
            seq=[2]+[vocab.get(w,1) for w in tokens(name)]+[2]+[vocab.get(w,1) for w in tokens(s)]
            inputs.append((seq+[0]*64)[:64])
            targets.append(classes.index(label) if label in classes else -1)
            ids.append((episode,name))
    return torch.tensor(inputs,device='cuda'),torch.tensor(targets,device='cuda'),ids
x,y,_=encode(train)
vx,vy,ids=encode(val)
print(torch.cuda.get_device_name(),x.shape,vx.shape,classes,flush=True)
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(len(vocab)+3,192)
        self.pos=nn.Parameter(torch.randn(1,64,192)*.1)
        self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(192,6,512,.1,batch_first=True,norm_first=True),3,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,len(classes)))
    def forward(self,x):
        return self.head(self.layers(self.embed(x)+self.pos,src_key_padding_mask=x.eq(0))[:,0])
model=Policy().cuda()
opt=torch.optim.AdamW(model.parameters(),lr=.0007,fused=True)
start=time.time()
for epoch in range(12):
    model.train()
    for idx in torch.randperm(len(y),device='cuda').split(1024):
        with torch.autocast('cuda',torch.bfloat16):
            loss=nn.functional.cross_entropy(model(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        pred=torch.cat([model(z).float() for z in vx.split(1024)]).argmax(1)
    print(epoch+1,round(time.time()-start,2),loss.item(),(pred==vy).float().mean().item(),flush=True)
    if epoch in (0,11):
        plans={}
        for (eid,name),p in zip(ids,pred.tolist()):
            plans.setdefault(eid,{})[name]=classes[p]
        exact=sum(plans[eid]==d for _,eid,_,d in val)
        print('exact',exact,len(val),flush=True)
        json.dump(dict(plans=plans,exact=exact,total=len(val),train=len(train),accuracy=(pred==vy).float().mean().item(),epoch=epoch+1),open(f'grounding/plans{epoch+1}.json','w'))
torch.save(dict(model=model.state_dict(),vocab=vocab,classes=classes),'grounding/policy.pt')
