"""Hold first parameter displacement fixed and change only the stored Adam history."""
import json,torch
from escape import grad,value,G
torch.set_default_device('cuda');torch.set_default_dtype(torch.float64)
assert torch.cuda.is_available()
z=torch.zeros(2);h=grad(z,torch.tensor(G),1.4)[:2].mean(0)
rows=[]
for mf,vf in [(1,1),(1/64,1),(1,1/64**2),(1/64,1/64**2)]:
    m=.1*h*mf;v=.001*h.square()*vf;x=.005*h/(h.abs()+1e-8)
    for t in range(2,129):
        g=grad(x,z,1.4);m=.9*m+.1*g;v=.999*v+.001*g.square()
        x+=.005*m/(1-.9**t)/((v/(1-.999**t)).sqrt()+1e-8)
    rows.append(dict(first_moment_scale=mf,second_moment_scale=vf,gain=float(100*(value(x,1.4)-value(z,1.4)))))
print(json.dumps(rows))
