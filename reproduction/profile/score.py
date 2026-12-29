from pathlib import Path
import numpy as np
import hashlib, time, csv, sys, json, os, argparse
import ctypes as ct
import torch
from torch import nn
from torch.nn import functional as F
from generate import D, RUN, ROOT, read_raw, spec, parts as shardcounts, compute
from runtime import local
from ew_ensemble.experts import Experts
from ew_ensemble.predictors import forecast
from ew_ensemble.backtest import Replay,route,combine,observed,delayed,context
from ew_ensemble.backtest import context as ensemble_context
torch.set_num_threads(1)

# common.py
day=dict(ETTh1=24,ETTh2=24,ETTm1=96,ETTm2=96,Weather=144,Traffic=24,Electricity=24,PEMS03=288,PEMS08=288)
cols='level12 wave12 MAE MSE levelH waveH'.split()

# common.py
def parts(y):
 z=y.reshape(*y.shape[:-1],-1,12)
 m=z.mean(-1,keepdims=True)
 return m,z-m
def spans(n):
 hs=spec[n]['horizons'];return list(zip([0]+hs,hs))

# long.py
def annual(y,a,d,H):
 t=np.arange(len(y)+H)*(2*np.pi/(365.25*d))
 if a<d*350:return np.zeros_like(t,dtype='f')
 U=np.column_stack([np.ones(a),np.sin(t[:a]),np.cos(t[:a])])
 w=np.linalg.lstsq(U,y[:a],rcond=None)[0]
 r2=1-np.var(y[:a]-U@w)/max(np.var(y[:a]),.00001)
 return ((np.sin(t)*w[1]+np.cos(t)*w[2])*np.clip((r2-.4)/.28,0,1)).astype('f')
def windows(y,ids,w):
 assert min(ids)>=w and max(ids)<=len(y)
 return np.lib.stride_tricks.sliding_window_view(y,w)[ids-w]
def context(y,t,d,H):
 week=d*7
 L=min(week*2,2016)
 short=windows(y,t,96)
 lo=windows(y,t,L)
 mean=lo.mean(-1,keepdims=True)
 sd=np.sqrt(lo.var(-1,keepdims=True)+.025)
 u=windows(y,t,720)
 # Include recent details, 6-step summaries, old high-frequency periodic evidence.
 def z(x):return ((x-mean)/sd).clip(-5,5)
 days=windows(y,t,7*d).reshape(len(t),7,d).mean(1)
 weeks=.5*(windows(y,t,week)+windows(y,t-week,week))
 def pooled(v):
    k=max(1,v.shape[1]//120)
    k=next(i for i in range(k,k+24) if v.shape[1]%i==0)
    return v.reshape(len(t),-1,k).mean(-1)
 F=np.concatenate((z(short),1.4*z(u.reshape(len(t),120,6).mean(-1)),z(pooled(days)),z(pooled(weeks)),z(pooled(lo)),mean*.2),1)
 lead=np.arange(H)
 ref=.50*days[:,lead%d]+.25*weeks[:,lead%week]+.25*mean
 return F,ref,sd
def train_shared(y,a,d,H):
 C=len(y);step=max(2*d*7,720)
 size=min(72000,(a-step-H)*C); assert size>0
 X=[];Y=[]
 rng=np.random.default_rng(2307)
 for c,x in enumerate(y):
    i=np.sort(rng.choice(a-step-H+1,size=(size*(c+1)//C-size*c//C),replace=False))+step
    if not len(i):continue
    yr=annual(x,a,d,H)
    u=x-yr[:a]
    f,ref,sc=context(u,i,d,H)
    target=(windows(u,i+H,H)-ref)/sc
    X.append(f);Y.append(target.clip(-6,6))
 F=np.concatenate(X);g=np.concatenate(Y);del X,Y
 # Regularization relative to average marginal feature energy.
 xx=(F.T@F).astype('d')
 ridge=.035*xx.trace()/len(xx)
 B=np.linalg.solve(xx+ridge*np.eye(len(xx)),(F.T@g).astype('d')).astype('f')
 return B
def seasonal_features(u,t,d,lead):
 # One target per origin or a grid of targets. Nothing beyond t-1.
 t=np.asarray(t);w=7*d
 def run(k):
    c=np.pad(u.cumsum(dtype='d'),(1,0))
    return ((c[t]-c[t-k])/k).astype('f')
 anchor=run(w)
 x=[u[t-1],run(6),run(24),run(d),run(3*d),run(2*w),run(4*w)]
 assert t.min()>=4*w and t.max()<=len(u)
 phase=[]
 for per,m in ((d,7),(w,4)):
    ix=t+lead%per-per
    seq=[u[ix-j*per] for j in range(m)]
    phase.extend([seq[0],sum(seq[:2])*.5,sum(seq)/m])
 return np.stack([v-anchor for v in x+phase],-1),anchor
def train_individual(u,d,segments):
 rng=np.random.default_rng(1729)
 mat=[]
 for l,h in segments:
    t=rng.integers(28*d,len(u)-h+1,size=8500)
    lead=rng.integers(l,h,len(t))
    X,m=seasonal_features(u,t,d,lead)
    target=u[t+lead]-m
    scale=np.sqrt(np.mean(target**2)+.015)
    w=np.ones_like(target)
    for j in range(2):
        a=X.T*w
        r=a@X
        b=np.linalg.solve(r+np.eye(r.shape[0])*.018*len(X)*scale**2,a@target)
        w=.5+.5*scale/(np.abs(target-X@b)+.45*scale)
    mat.append(b)
 return np.array(mat,dtype='f')
def predict(y,t,d,a,hs,shared,personal):
 H=hs[-1][1];yr=annual(y,a,d,H);u=y-yr[:len(y)]
 f,b,sc=context(u,t,d,H)
 season=yr[t[:,None]+np.arange(H)]
 R=b+sc*(f@shared)+season
 P=np.empty_like(R)
 # Compute the same coefficients as seasonal_features without repeating slow features.
 w=d*7
 slow,m=seasonal_features(u,t,d,0)
 for j,(l,h) in enumerate(hs):
    v=personal[j]
    P[:,l:h]=(m+slow[:,:7]@v[:7])[:,None]
    for per,k,count in ((d,7,7),(w,10,4)):
        ix=t[:,None]+np.arange(l,h)%per-per
        basis=np.zeros(len(u),dtype='f')
        for r in range(count):
            coef=v[k+2]/count+(v[k+1]*.5 if r<2 else 0)+(v[k] if r==0 else 0)
            basis[r*per:]+=coef*u[:len(u)-r*per]
        P[:,l:h]+=basis[ix]-v[k:k+3].sum()*m[:,None]
 return R,P+season

# bank.py
def patches(x,i,d):
 w=7*d
 center=windows(x,i, w).mean(1,keepdims=True)
 scale=np.sqrt(windows(x,i,w).var(1,keepdims=True)+.04)
 def pool(k,width):
    a=windows(x,i,k*width).reshape(len(i),k,width).mean(-1)
    return ((a-center)/scale).clip(-4,4)
 f=np.concatenate((pool(24,1),pool(24,4),pool(48,12),pool(28,d),pool(28,max(1,w//28))),1)
 return f,center,scale
def personal_bank(y,a,d,H):
 year=annual(y[:a],a,d,H)
 x=y[:a]-year[:a]
 i=np.arange(max(28*d,576),a-H+1,max(1,a//2600))
 f,m,s=patches(x,i,d)
 y=((windows(x,i+H,H)-m)/s).clip(-5,5)
 g=f.T@f
 B=np.linalg.solve(g+np.eye(len(g))*len(i)*.23,f.T@y)
 return B.astype('f')
def bank(y,t,d,a,hs,G,C,K):
 H=hs[-1][-1]
 R,P=predict(y,t,d,a,hs,G,C)
 yr=annual(y,a,d,H)
 u=y-yr[:len(y)]
 f,m,s=patches(u,t,d)
 Kout=m+s*(f@K)+yr[t[:,None]+np.arange(H)]
 return R,P,Kout

# seasonal_net.py
class History:
    def __init__(self,x,a,d,h):
        self.d=d;self.w=7*d;self.h=h;self.a=a
        self.yr=torch.tensor(np.stack([annual(y,a,d,h) for y in x]))
        self.x=torch.tensor(x)-self.yr[:,:x.shape[1]]
        self.table=[]
        for period,count in [(d,7),(self.w,4)]:
            # At position j this table consumes only values <= j.
            t=self.x.clone()
            for i in range(1,count):t[:,period*i:]+=self.x[:,:-period*i]
            self.table.append(t/count)
        self.phase=[torch.arange(h)%p-p for p in [d,self.w]]
        self.hist=torch.arange(-max(720,self.w),0)
        self.lead=torch.arange(h)
    def pack(self,c,t):
        u=self.x[c[:,None],t[:,None]+self.hist]
        w=u[:,-self.w:]
        m=w.mean(1,True);s=(w.var(1,keepdim=True,correction=0)+.02).sqrt()
        x=((u-m)/s).clamp(-6,6)
        q=t[:,None]
        z=[]
        for a,b in zip(self.table,self.phase):
            z.append(((a[c[:,None],q+b]-m)/s).clamp(-6,6))
        v=((self.x[c[:,None],q+self.phase[1]]-m)/s).clamp(-6,6)
        last=x[:,-96:]
        features=torch.cat([last,x[:,-720:].reshape(len(t),60,12).mean(2),
                   x[:,-self.w:].reshape(len(t),84,-1).mean(2),
                   last.mean(1,True),last.std(1,keepdim=True),m.clamp(-5,5),s.log()],1)
        return features,z[0],z[1],v,m,s
class Season(nn.Module):
    def __init__(self,C,H):
        super().__init__()
        self.code=nn.Embedding(C,12)
        self.body=nn.Sequential(nn.Linear(256,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.18),
                                 nn.Linear(192,160),nn.LayerNorm(160),nn.GELU(),nn.Dropout(.15))
        self.forecast=nn.Linear(160,H)
        self.skip=nn.Linear(244,H,bias=False)
        self.head=nn.Linear(160,4*(H//12))
        self.prior=nn.Parameter(torch.tensor([.4,.3,.1,.2]))
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,c,p):
        x,u,v,w,_,_=p
        z=self.body(torch.cat([x,self.code(c)],1))
        a,b,e,f=(self.prior+.30*self.head(z).view(len(c),-1,4).tanh()).repeat_interleave(12,1).unbind(-1)
        return a*u+b*v+e*w+f*x[:,90:96].mean(1,True)+self.forecast(z)+.28*self.skip(x)

# seasonal_net.py
def loadQ(n):
 models=[]
 for seed in [17,39]:
    model=Season(spec[n]['columns'],max(spec[n]['horizons']))
    model.load_state_dict(torch.load(D/'stats'/f'{n}.q{seed}.pt',weights_only=True,map_location='cpu'))
    models.append(model.eval())
 return models
@torch.inference_mode()
def qpred(models,history,c,t):
 out=[]
 for ix in torch.tensor(t).split(512):
    idx=torch.full_like(ix,c);ch=torch.zeros_like(ix)
    p=history.pack(ch,ix)
    z=sum(net(idx,p) for net in models)*.5
    out.append(z*p[-1]+p[-2]+history.yr[0,ix[:,None]+history.lead])
 return torch.cat(out).contiguous().numpy()

# policy.py
def coeff(w,r=.25):
    left=1-w.sum(-1,keepdims=True)
    return np.concatenate([left*(1-r),left*r,w],-1)

# robust.py
arms='Dual FirstLag Online QOnly SquareQ Robust Soft RobustLag RobustPlus Profile Whole'.split()
def profile(y,t,d,H):
    # Median of five past weeks and seven past days, aligned to the lead.
    def one(w,k):
        assert min(t)>=w*k
        temp=np.lib.stride_tricks.sliding_window_view(y,(k-1)*w+1)[:,::w]
        buf=np.pad(np.median(temp,1),((k-1)*w,0))
        return buf[t[:,None]+np.arange(H)%w-w]
    return .5*one(d,7)+.5*one(7*d,5)
def design(base,alts,y,t,l,h,d):
    n=(len(base)+11)//12
    # Fields are R,P,K,Q,calendar and target, relative to the issue-time anchor.
    out=np.zeros((n,2,3,6,6));cnt=np.zeros(n)
    for b in sorted({l,l+12*((h-l)//24),h-12}):
        lag=b//12+1
        if lag>=n:continue
        j=np.arange(n-lag)*12
        assert (j+b+12==12*np.arange(lag,n)).all()
        truth=y[t+j[:,None]+b+np.arange(12)]
        B=base[j,b:b+12]
        z=np.stack([p[j,b:b+12]-B for p in alts]+[truth-B],1).astype('d')
        mu=z.mean(-1,keepdims=True)
        for q,X in enumerate((np.broadcast_to(mu,z.shape),z-mu,z)):
            # Adaptive absolute-error weights per observed block.
            scale=np.sqrt(.025+np.mean(X[:,-1:]**2,axis=-1,keepdims=True))
            weight=.22+.78*scale/(.30*scale+np.abs(X[:,-1:]))
            out[lag:,0,q]+=(X@X.transpose(0,2,1))/12
            out[lag:,1,q]+=((X*weight)@X.transpose(0,2,1))/12
        cnt[lag:]+=1
    c=out.cumsum(0);m=cnt.cumsum()
    ix=np.maximum(np.arange(n)-max(56,d*14//12)+1,0)
    v=c-np.concatenate((np.zeros_like(c[:1]),c))[ix]
    num=m-np.r_[0,m][ix]
    return .5*(c+v*(m/num.clip(1))[:,None,None,None,None]),m
def fit(z,reg,cap,indices):
    G=z[...,:5,:5];g=z[...,:5,5]
    gram=G+np.eye(5)*(reg*z[...,5:6,5:6]+1e-9)
    w=np.zeros_like(g)
    for _ in range(4):
        for i in indices:
            w[...,i]=np.maximum(0,w[...,i]+(g[...,i]-(gram[...,i,:]*w).sum(-1))/gram[...,i,i])
        w*=cap/np.maximum(cap,w.sum(-1,keepdims=True))
    return w
def adaptive(n,dual,lag,alts,y,start):
    base=.75*dual+.25*lag
    ws=[]
    for l,h in spans(n):
        a,m=design(base,alts,y,start,l,h,day[n])
        conf=(m/(m+32))[:,None,None]
        z=a[:,0,:2];r=a[:,1,:2];other=a[:,1,2:]
        w=fit(z,.038,.8,range(3))*conf
        q=fit(r,.038,.8,[3])*conf
        sq=fit(z,.038,.8,range(4))*conf
        robust=fit(r,.038,.8,range(4))*conf
        # Back off if a correction raises historical unweighted component MSE.
        def bound(v):
            dot=(v*z[...,:5,5]).sum(-1)
            cost=((z[...,:5,:5]@v[...,None])[...,0]*v).sum(-1)
            return v*np.clip(1.8*dot/np.maximum(cost,1e-10),0,1)[...,None]
        protected=bound(robust)
        profileW=bound(fit(r,.038,.8,range(5))*conf)
        big=bound(fit(r,.012,.95,range(4))*(m/(m+12))[:,None,None])
        whole=bound(np.broadcast_to(fit(other,.038,.8,range(4))*conf,robust.shape))
        delayed=protected[np.maximum(0,np.arange(len(m))-min(spec[n]['horizons'])//12)]
        empty=np.zeros_like(robust)
        ws.append(np.stack([coeff(empty,0),coeff(empty,1)]+[coeff(b) for b in
            (w,q,sq,protected,protected*.5,delayed,big,profileW,whole)],1))
    out=np.stack(ws,1)
    assert np.max(abs(out.sum(-1)-1))<1e-9 and out.min()>=-1e-9
    return np.ascontiguousarray(out)
def issue7(weights,forecasts,hs):
    # forecasts: 5 x H. weights: segments x policies x 2 x 5.
    curves=[]
    for k,(l,h) in enumerate(hs):
        m,w=parts(forecasts[:,l:h].astype('d'))
        curves.append((np.einsum('af,fij->aij',weights[k,:,0],m)+np.einsum('af,fij->aij',weights[k,:,1],w)).reshape(len(arms),-1))
    return np.concatenate(curves,axis=-1)

# restore.py
def fixed(a,d,l,r,which):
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
def pooled(lr):return {k:x.numpy() for k,x in replay.pool_sum(lr).items()}
@torch.inference_mode()
def render(lr):
    start,end=lr
    d=replay.d
    shape=(end-start,2,len(d.ids),d.h)
    mem=np.empty(shape,dtype='float32')
    cap=max(1,3700000//(len(d.ids)*d.h))
    for l in range(start,end,cap):
        r=min(l+cap,end)
        a,z=replay.read(l,r)
        q=ensemble_context(d,a,z,l,r)
        f=fixed(a,d,l,r,which)
        ob={u:observed(q,u,h,False) for u,h in replay.spans}
        loc={u:delayed(a,z,d.ids,d.x[l:r],u,h) for u,h in replay.spans}
        out=torch.full((2,*a.shape),float('nan'))
        for u,h,bank in combine(model,q,(l,r),ob,loc,replay.pool,replay.bank):
            for j,choices in enumerate(which):
                for k in np.unique(choices):
                    ix=torch.from_numpy(np.where(choices==k)[0])
                    if k in f:
                        rows,v=f[k]
                        out[j,ix,:,u:h]=v[torch.searchsorted(rows,ix),:,u:h]
                    else:out[j,ix,:,u:h]=bank[k][ix]
        assert torch.isfinite(out).all()
        mem[l-start:r-start]=out.permute(2,0,1,3).numpy()
    return mem

# evaluate2.py
lib=ct.CDLL(str(RUN/'.runtime'/'score7.so'))
lib.evaluate.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
lib.evaluate.restype=None
def score(out,p,y,w,hs):
    N=len(p[0])
    ends=np.array([h for _,h in hs],dtype=np.int32)
    assert y.dtype==np.float32 and y.flags.c_contiguous and w.dtype==np.float64 and w.flags.c_contiguous
    assert len(p)==7 and all(x.dtype==np.float32 and x.shape==(N,ends[-1]) and x.flags.c_contiguous for x in p)
    assert out.dtype==np.float64 and out.shape==(len(ends),N,len(arms),6) and out.flags.c_contiguous
    assert len(arms)<=32 and w.shape==((N+11)//12,len(ends),len(arms),2,7)
    ptr=(ct.c_void_p*7)(*[x.ctypes.data for x in p])
    lib.evaluate(N,len(y),len(ends),len(arms),ends.ctypes.data,ptr,y.ctypes.data,w.ctypes.data,out.ctypes.data)
def checks(n,c,t,y,a,hs,d,shared,personal,K,models,p,w,out):
    N=len(p[0]); H=hs[-1][-1]
    emax=0.;future=0.;delay=0.
    for j in [0,13,N//2,N-1]:
        # Rebuild extra forecasts with no future observations in memory.
        r=bank(y[:t+j],np.array([t+j]),d,a,hs,shared,personal,K)
        r=(*r,qpred(models,History(y[None,:t+j],a,d,H),c,[t+j]),profile(y[:t+j],np.array([t+j]),d,H))
        future=max(future,max(float(abs(ref[0]-arr[j]).max()) for ref,arr in zip(r,p[2:])))
        # Drop all later forecasts; alter all future labels at the new decision.
        z=y.copy();z[t+j:]+=100
        changed=adaptive(n,p[0][:j+1],p[1][:j+1],[v[:j+1] for v in p[2:]],z,t)
        delay=max(delay,float(np.max(abs(changed-w[:len(changed)]))))
        yh=issue7(w[j//12],np.stack([v[j] for v in p]),hs)
        for it,(_,h) in enumerate(hs):
            if t+j+h>len(y):continue
            e=yh[:,:h]-y[t+j:t+j+h]
            m,s=parts(e)
            l=(m*m).mean((1,2));b=(s*s).mean((1,2));z=e.mean(1)**2
            exact=np.stack([l,b,abs(e).mean(1),(e*e).mean(1),z,l+b-z],1)
            emax=max(emax,float(abs(exact-out[it,j]).max()))
    assert emax<1e-9 and future<1e-4 and delay<1e-10,(n,c,emax,future,delay)
    return [emax,future,delay]

# evaluate2.py
def run(item):
 n,l,r=item;ts=time.time()
 info=spec[n];hs=spans(n);d=day[n];a=info['end_train'];t=info['first'];N=info['end_test']-t-hs[0][-1]+1
 j=np.arange(t,t+N)
 x=replay.d.x.numpy()
 f=np.load(D/'stats'/f'{n}.fit.npz')

 assert f['train_sha']==hashlib.sha256(x[:,:a].tobytes()).hexdigest()
 shared=f['shared'];personal=f['personal'];models=loadQ(n)
 pred=render((l,r))
 out=np.zeros((len(hs),N,len(arms),6))
 route=np.zeros((len(hs),len(arms),2,7))
 assert pred.shape==(r-l,2,N,hs[-1][-1])
 for c in range(l,r):
    y=x[c];dual,lag=pred[c-l]
    kc=personal_bank(y[:a],a,d,hs[-1][-1])
    aux=bank(y,j,d,a,hs,shared,personal[c],kc)
    aux=(*aux,qpred(models,History(y[None],a,d,hs[-1][-1]),c,j),profile(y,j,d,hs[-1][-1]))
    p=[dual,lag]+[np.ascontiguousarray(u,dtype=np.float32) for u in aux]
    w=adaptive(n,dual,lag,p[2:],y,t)
    route+=w.mean(0)
    score(out,p,y[t:],w,hs)
    if c==l:
        test=checks(n,c,t,y,a,hs,d,shared,personal[c],kc,models,p,w,out)
 assert np.isfinite(out).all()
 return out[:,:,arms.index('Profile')].copy(),test,time.time()-ts

def write_csv(p,rows):
    with local(p).open('x',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)

def main():
    global n,model,replay,which
    start=time.monotonic()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=list(spec))
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    n=args.task
    meta=spec[n]
    model=Experts(n,D/'weights')
    raw=read_raw(n,model)
    if not local(RUN/'review'/f'{n}.ready').is_file(): raise ValueError('Run review first')
    files=[local(RUN/'work'/f'{n}.{i}.npy') for i in range(shardcounts[n])]
    replay=Replay(model,raw,meta['first'],files)
    with np.load(local(RUN/'review'/f'{n}.npz')) as z:
        assert list(z['names'])==replay.names and np.array_equal(z['origins'],replay.d.ids.numpy())
        stats={h:z['all_'+str(h)] for h in model.hs}
    which=np.array([route(replay.names,stats,k)[1] for k in ('Dual','FirstLag')])
    c=model.d.c
    count=min(c,12)
    threads=min(args.workers,count)
    slices=[(c*i//count,c*(i+1)//count) for i in range(count)]
    print(n,'route',time.monotonic()-start,flush=True)
    replay.merge([{k:torch.from_numpy(x) for k,x in s.items()} for s in compute(pooled,slices,threads)])
    print(n,'pool',time.monotonic()-start,flush=True)
    ps=compute(run,[(n,l,r) for l,r in slices],threads)
    out=sum(p[0] for p in ps)/c
    checks=np.max([p[1] for p in ps],axis=0)
    print(n,'checks',checks,flush=True)
    rows=[]
    for i,h in enumerate(meta['horizons']):
        m=meta['end_test']-meta['first']-h+1
        x=out[i,:m]
        assert np.isfinite(x).all() and (x>=-1e-9).all() and (out[i,m:]==0).all()
        for j in [0,4]:assert abs(x[:,j]+x[:,j+1]-x[:,3]).max()<1e-10
        scores=x.mean(0)
        rows.append(dict(task=n,arm='Profile',H=h,count=m,**dict(zip(cols,scores))))
    audits=dict(task=n,shards=count,channels=c,first=meta['first'],end_test=meta['end_test'],
                cases=sum(r['count'] for r in rows),scorer_gap=checks[0],prefix_gap=checks[1],
                feedback_gap=checks[2],worker_seconds=sum(p[2] for p in ps),seconds=time.monotonic()-start)
    write_csv(RUN/'results'/f'{n}.audit.csv',[audits])
    write_csv(RUN/'results'/f'{n}.csv',rows)
    print(n,'MSE/MAE',np.mean([[r['MSE'],r['MAE']] for r in rows],0),audits,flush=True)

if __name__=='__main__':main()
