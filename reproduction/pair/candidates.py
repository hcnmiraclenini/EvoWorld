"""From profile/source/restore.py, with model made an explicit argument."""
import numpy as np
import torch
from ew_ensemble.predictors import forecast

def fixed(model,a,d,l,r,which):
    out={}
    for k in ('Absolute','Median'):
        rows=torch.tensor(np.where((which[0]==k)|(which[1]==k))[0])
        if not len(rows):continue
        pick={o[0] for rule in model.p['mae'] for o in rule['rules'][k]['choice'] if o[-1]}
        assert pick<={'Day','Both','Week','Mode','Absolute'}
        result=[]
        for ids in rows.split(max(1,1024//(r-l))):
            t=d.ids[ids].repeat_interleave(r-l)
            c=torch.arange(l,r).repeat(len(ids))
            A=a[ids].flatten(0,1)
            cur={'A':A}
            for nm,w in [('Day',d.day),('Week',d.week)]:
                if nm in pick or 'Both' in pick:
                    idx=t[:,None]+torch.arange(min(w,d.h))-w
                    m=torch.stack([d.x[c[:,None],idx-min(j,(d.nw if w==d.week else 5)-1)*w] for j in range(5)],-1).median(-1).values
                    cur[nm]=m[:,torch.arange(d.h)%w]
            if 'Both' in pick:cur['Both']=.5*(cur['Day']+cur['Week'])
            if 'Mode' in pick:
                v,rate=d.modal[c].split(1,1)
                cur['Mode']=A+torch.where(rate>=.08,(v-A)*torch.exp(-((v-A)/.42).square()),0.)
            if 'Absolute' in pick:
                u=d.x[c[:,None],t[:,None]+torch.arange(-d.L,0)]
                cur['Absolute']=sum(d.models['Absolute',j](d,u,c) for j in range(3))/3
            result.append(forecast(cur,model.p['mae'],k,'').reshape(len(ids),r-l,-1).float())
        out[k]=(rows,torch.cat(result))
    return out
