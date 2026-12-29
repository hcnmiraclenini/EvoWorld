"""Per component nonnegative regression over timestamped, realized errors."""
from common import *
arms='Dual FirstLag Half Split Anchor Val Online Lag Bridge HalfStep Bold Level DOnly'.split()
def ledger(base,alts,y,start,l,h,d):
    # k-th decision is at start + 12*k. Only form observed labels for blocks
    # ending BEFORE the next prediction's first target.
    N=(len(base)+11)//12
    logs=np.zeros((N,2,4,4))
    count=np.zeros(N)
    for b in sorted({l,l+12*((h-l)//24),h-12}):
        lag=b//12+1
        if lag>=N:continue
        j=12*np.arange(N-lag)
        assert (j+b+12==12*np.arange(lag,N)).all() and j[-1]+b+12<len(base)
        ix=j[:,None]+b+np.arange(12)
        truth=y[start+ix]
        assert start+ix.max()<start+len(base)
        B=base[j,b:b+12]
        Z=np.stack([p[j,b:b+12]-B for p in alts]+[truth-B],1).astype('d')
        mu=Z.mean(-1,keepdims=True)
        for i,A in enumerate([mu,Z-mu]):
            logs[lag:,i]+=A@A.transpose(0,2,1)/A.shape[-1]
        count[lag:]+=1
    c=logs.cumsum(0);m=count.cumsum()
    first=np.maximum(np.arange(N)-max(56,d*14//12),-1)
    v=c-np.concatenate([np.zeros_like(c[:1]),c])[first+1]
    num=m-np.r_[0,m][first+1]
    return .5*(c+v*(m/num.clip(1))[:,None,None,None]),m
def solve(z,reg=.038,cap=.8):
    G=z[...,:3,:3];g=z[...,:3,3]
    I=np.eye(3)
    gram=G+I*(reg*z[...,3:4,3:4]+1e-9)
    w=np.zeros_like(g)
    for _ in range(4):
        for i in range(3):
            w[...,i]=np.maximum(0,w[...,i]+(g[...,i]-(gram[...,i,:]*w).sum(-1))/gram[...,i,i])
        w*=cap/np.maximum(cap,w.sum(-1,keepdims=True))
    gain=((2*g-(G@w[...,None])[...,0])*w).sum(-1,keepdims=True)
    return np.where(gain>0,w,0.)
def coeff(w,r=.25):
    left=1-w.sum(-1,keepdims=True)
    return np.concatenate([left*(1-r),left*r,w],-1)
def policy(n,Dual,FirstLag,alts,y,start,val):
    base=Dual*.75+FirstLag*.25
    hs=spans(n);N=(len(base)+11)//12
    assert len(y)>=start+len(base)-1 and len(val)==len(hs)
    weights=[]
    for it,(l,h) in enumerate(hs):
        past,m=ledger(base,alts,y,start,l,h,day[n])
        pastD,m2=ledger(Dual,alts,y,start,l,h,day[n])
        mass=64
        prior=val[it][None]
        idx=np.arange(N)-hs[0][-1]//12
        lagged=past[idx.clip(0)]*(idx>=0)[:,None,None,None]
        W=solve(past+mass*prior)
        zero=np.zeros_like(W)
        vals=np.broadcast_to(solve(prior),W.shape)
        online=solve(past)*(m/(m+32))[:,None,None]
        lag=solve(lagged+mass*prior)
        bold=solve(past+24*prior,.009,.95)
        donly=solve(pastD+mass*prior)
        level=W.copy();level[:,1]=0
        weights.append(np.stack([coeff(zero,0),coeff(zero,1),coeff(zero,.5),
                 coeff(zero,np.array([.65,.15])[None,:,None]),coeff(zero),coeff(vals),
                 coeff(online),coeff(lag),coeff(W),coeff(.5*W),coeff(bold),coeff(level),coeff(donly,0)],1))
    out=np.stack(weights,1)
    assert np.max(abs(out.sum(-1)-1))<1e-6 and out.min()>=-1e-8
    return np.ascontiguousarray(out,dtype='d')
def issue(weights,forecasts,hs):
    # forecasts: 5 x H. weights: segments x policies x 2 x 5.
    curves=[]
    for k,(l,h) in enumerate(hs):
        m,w=parts(forecasts[:,l:h].astype('d'))
        curves.append((np.einsum('af,fij->aij',weights[k,:,0],m)+np.einsum('af,fij->aij',weights[k,:,1],w)).reshape(len(arms),-1))
    return np.concatenate(curves,axis=-1)
