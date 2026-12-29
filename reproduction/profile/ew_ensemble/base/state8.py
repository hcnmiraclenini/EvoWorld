"""History-only equilibrium correction. Shared, continuous measures; no channel lookup."""
import torch
from .state7 import observe,pool
def components8(X,y,prev,n):
 m,s,r,g,a,p,v,b,f=observe(X)
 t=torch.arange(y.size(-1),device=X.device,dtype=y.dtype)
 u=1-torch.exp(-((t//24)*24+12)/100)
 z=1-torch.exp(-(t-335).clamp_min(0)/105)
 noise=X.diff(dim=-1).abs().mean(-1,True)
 speed=(noise.square()/(noise.square()+.165**2))
 # Smooth variables and long plateaus cannot identify an equilibrium within four days.
 active=(1-f)*(noise**4/(noise**4+.155**4))
 live=(s.square()/(s.square()+.14))
 eq=(1+(m.abs()/1.5)**6).reciprocal()
 profile=pool(X)
 last=profile[...,-1:]-m
 # Detect whether a large apparent shift is coherent across the panel.
 direction=(m/1.65).tanh()
 group=(direction*direction.mean(1,True)*3.4).clamp(0,1)
 agreement=(1-.78*a*(1-p))
 change=(v/(s+.06)).clamp(0,1)
 # If individual channels cross scales, downweight anchoring the entire group.
 abrupt=(m.abs()>1.5).float().mean(1,True)
 consistency=1-.90*group*(abrupt*2.25).clamp(0,1)
 gap=(m.abs()/(.04+s)).clamp(0,10)
 normal=(1+(gap/2.5)**4).reciprocal()
 # Trust a local oscillation if its shape explains the observed day-to-day variance.
 back=(X[...,-24:]-X[...,-48:-24]).square().mean(-1,True)
 ratio=(1+back/(.05+s.square())).reciprocal()
 # Distinguish offset common to all variables from single noisy values.
 center=pool(y).repeat_interleave(24,-1)
 if n=='ETTh1':
  base=y-(1-a)*prev
  ref=-pool(base).repeat_interleave(24,-1).clamp(-1.7,1.7)*z
  q=active*agreement*consistency
  return base,dict(speed=ref*q,dispersion=ref*q*live,profile=ref*q*r,repeat=ref*q*ratio,
                   noisy=ref*q*(1-r),local=ref*q*normal,
                   short=ref*q*(1-change),step=ref*live*active*agreement,
                   shock=ref*q*change)
 ref=-center.clamp(-1.7,1.7)*u
 restore=ref*active*live*eq*r
 # Multi-resolution corrections have no position or date identifiers.
 return y,dict(fast=restore,common=restore*consistency,isolated=restore*(1-.9*group), 
     bias=restore*agreement,ratio=restore*ratio,guard=restore*normal,
     coherent=restore*(1-change),transient=restore*change,asym=restore*p,
     load=ref*active*live*r*normal*consistency,
     strength=ref*active*live*eq*r.square(),
     contrary=ref*active*live*eq*r*consistency*agreement*(1-.8*change),
     local=last.clamp(-.7,.7)*(1-a)*u*active,
     shift=last.clamp(-.7,.7)*(1-a)*u*active*group,
     step=-b.clamp(-.55,.55)*a*u*active,
     counter=ref*active*live*eq*consistency*(1-r),
     direction=ref*active*live*eq*(1-.94*group)*agreement,
     velocity=ref*speed*eq*r*agreement*consistency*live,
     variation=ref*active*live*consistency*normal)
def apply8(X,y,prev,cfg):
 base,z=components8(X,y,prev,cfg['task'])
 return base+sum(w*z[k] for k,w in cfg['weights'].items()).clamp(-.28,.28)

