"""Vectorized CUDA dynamics for three finite-horizon goal-reaching tasks."""
import math
import torch as t

def uniform(shape, a=-1., b=1.):
    return t.rand(shape, device="cuda") * (b-a) + a

class Task:
    def __init__(self, name, noisy):
        self.name, self.noisy = name, noisy
        self.h = {"car":120, "arm":46, "gate":50}[name]
        self.ad = 1 if name == "car" else 2
        self.radius = {"car":.055, "arm":.12, "gate":.105}[name]

    def start(self, shape):
        if self.name == "car":
            pos = uniform((*shape,1), -.6,-.4)
            return t.cat((pos,t.zeros_like(pos)), -1)
        if self.name == "arm":
            q = uniform((*shape,2),-math.pi,math.pi)
            return t.cat((q,t.zeros_like(q)), -1)
        x = uniform((*shape,1),-.9,-.4)
        y = uniform((*shape,1),-.8,.8)
        return t.cat((x,y,t.zeros_like(x),t.zeros_like(y)),-1)

    def goals(self, s):
        shape = s.shape[:-1]
        if self.name == "car":
            left = uniform((*shape,1),-1.13,-.81)
            right = uniform((*shape,1),.13,.48)
            return t.where(t.rand_like(left)<.5,left,right)
        if self.name == "gate":
            return t.cat((uniform((*shape,1),.4,.88),uniform((*shape,1),-.78,.78)),-1)
        angle = uniform((*shape,1),-math.pi,math.pi)
        radius = uniform((*shape,1),.3,.85)
        return radius*t.cat((angle.cos(),angle.sin()),-1)

    def achieved(self, s):
        if self.name == "car": return s[...,:1]
        if self.name == "gate": return s[...,:2]
        q,r = s[...,0],s[...,0]+s[...,1]
        return .5*t.stack((q.cos()+r.cos(),q.sin()+r.sin()),-1)

    def observation(self, s, goal, time_left):
        if self.name == "car":
            state = t.cat((s[...,:1], s[...,1:2]*12),-1)
        elif self.name == "arm":
            state = t.cat((s[...,:2].sin(),s[...,:2].cos(),s[...,2:]/4),-1)
        else:
            state = s
        return t.cat((state,goal,goal-self.achieved(s),time_left),-1)

    def step(self, s, a, w):
        a = a.clamp(-1,1)
        if self.name == "car":
            pos, vel = s.split(1,-1)
            force = a + (float(self.noisy)*.85)*w
            vel = (vel+.0015*force-.0025*(3*pos).cos()).clamp(-.07,.07)
            pos = (pos+vel).clamp(-1.2,.6)
            vel = t.where((pos<=-1.2)&(vel<0),0.,vel)
            return t.cat((pos,vel),-1)
        if self.name == "arm":
            q,v=s[...,:2],s[...,2:]
            q2=q[...,1]
            cosine,sine=q2.cos(),q2.sin()
            # Horizontal two-link arm. Each uniform rod has unit mass and length 0.5.
            m11=1/6+1/4+.25*cosine
            m12=1/12+.125*cosine
            m22=1/12
            mdet=m11*m22-m12.square()
            torque=.52*a + (.38*float(self.noisy))*w - .16*v
            v1,v2=v.unbind(-1)
            f1=torque[...,0]+.125*sine*(2*v1*v2+v2.square())
            f2=torque[...,1]-.125*sine*v1.square()
            acc=t.stack(((m22*f1-m12*f2)/mdet,(-m12*f1+m11*f2)/mdet),-1)
            v=(v+.07*acc).clamp(-5,5)
            return t.cat((q+.07*v,v),-1)
        p,v=s[...,:2],s[...,2:]
        v=(.78*v+.23*a+float(self.noisy)*.25*w).clamp(-1.5,1.5)
        p1=(p+.15*v).clamp(-1,1)
        crossed=(p[...,0]*p1[...,0]<=0)&(p[...,0]!=p1[...,0])
        fraction=-p[...,0]/t.where(crossed,p1[...,0]-p[...,0],1.)
        at_y=p[...,1]+fraction*(p1[...,1]-p[...,1])
        blocked=crossed&((at_y-.38).abs()>.23)
        x=t.where(blocked,p[...,0],p1[...,0])
        vx=t.where(blocked,0.,v[...,0])
        return t.stack((x,p1[...,1],vx,v[...,1]),-1)

    def behavior(self, s, goal):
        if self.name == "car":
            return t.where(s[...,1:2].abs()<.001,(goal-s[...,:1]).sign(),s[...,1:2].sign())
        p = self.achieved(s)
        if self.name == "gate":
            near_gate=(s[...,1:2]-.38).abs()<.13
            need=(s[...,0:1]<.08)&(~near_gate)
            waypoint=t.cat((t.minimum(s[...,0:1],s[...,0:1]*0-.11),s[...,1:2]*0+.38),-1)
            return (3*(t.where(need,waypoint,goal)-p)-.6*s[...,2:]).clamp(-1,1)
        # Jacobian-transpose controller supplies exploratory manipulation trajectories.
        q=s[...,0]; r=q+s[...,1]; dx,dy=(goal-p).unbind(-1)
        j2=.5*(-r.sin()*dx+r.cos()*dy)
        j1=j2+.5*(-q.sin()*dx+q.cos()*dy)
        return (3*t.stack((j1,j2),-1)-.36*s[...,2:]).clamp(-1,1)

    def success(self, s, goal):
        return (self.achieved(s)-goal).square().sum(-1,keepdim=True)<self.radius**2
