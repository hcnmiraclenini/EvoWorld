"""A common 96-hour state observer. No task names or channel IDs in the fitted correction."""
import torch

def pool(X):
    return X.unflatten(-1,(-1,24)).mean(-1)

def observe(X):
    d=pool(X)
    m=d.mean(-1,True)
    sd=(X.var(-1,keepdim=True)+.008).sqrt()
    w=X.unflatten(-1,(4,24))-d.unsqueeze(-1)
    rel=w.mean(-2).square().mean(-1,True)/(.014+w.square().mean((-1,-2))[...,None])
    flat=(X.diff(dim=-1).abs()<1e-5).float().mean(-1,True)
    # Simulate forecasting each of the last two observed days from the prefix.
    e0=d[...,:2].mean(-1,True)-d[...,2:3]
    e1=d[...,:3].mean(-1,True)-d[...,3:4]
    v=d.std(-1,keepdim=True)
    both=(e0*e1>0).float()*(e0*e1/(.024+v.square())).abs().clamp(0,1)
    retreat=(((d[...,:2].mean(-1,True)*e0+d[...,:3].mean(-1,True)*e1)/(.13+sd.square()))*3).sigmoid()
    mobility=sd.square()/(sd.square()+.10)
    # A level far outside the typical regime must not automatically be pushed back.
    regular=(1+(m.abs()/1.48)**6).reciprocal()
    gate=(1-flat)*mobility*regular
    return m,sd,rel,gate,both,retreat,v,(.35*e0+.65*e1),flat

