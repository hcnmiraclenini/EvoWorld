"""Ablation decisions. All rows in each fit are solved independently."""
import numpy as np


def moments(base,p,y,t,hs,d,blocks):
    n=(len(base)+11)//12
    out=np.zeros((n,len(hs),2,3,4,4));cnt=np.zeros((n,len(hs)))
    for k,(l,h) in enumerate(hs):
        for b in ([l] if blocks==1 else [l,h-12] if blocks==2 else sorted({l,l+12*((h-l)//24),h-12})):
            lag=b//12+1
            if lag>=n:continue
            j=np.arange(n-lag)*12
            assert (j+b+12==12*np.arange(lag,n)).all()
            truth=y[t+j[:,None]+b+np.arange(12)]
            B=base[j,b:b+12]
            z=np.stack([v[j,b:b+12]-B for v in p]+[truth-B],1).astype('d')
            mu=z.mean(-1,keepdims=True)
            for q,X in enumerate((np.broadcast_to(mu,z.shape),z-mu,z)):
                scale=np.sqrt(.025+np.mean(X[:,-1:]**2,axis=-1,keepdims=True))
                weight=.22+.78*scale/(.30*scale+np.abs(X[:,-1:]))
                out[lag:,k,0,q]+=(X@X.transpose(0,2,1))/12
                out[lag:,k,1,q]+=((X*weight)@X.transpose(0,2,1))/12
            cnt[lag:,k]+=1
    c=out.cumsum(0);m=cnt.cumsum(0)
    ix=np.maximum(np.arange(n)-max(56,d*14//12)+1,0)
    v=c-np.concatenate((np.zeros_like(c[:1]),c))[ix]
    num=m-np.vstack((np.zeros_like(m[:1]),m))[ix]
    return .5*(c+v*(m/num.clip(1))[:,:,None,None,None,None]),m,c,v,num


def solve(z,fl):
    g=z[...,:-1,-1]
    gram=z[...,:-1,:-1]+np.eye(g.shape[-1])*((0 if 'noRidge' in fl else .038)*z[...,-1:,-1:]+1e-9)
    w=np.zeros_like(g)
    limit=1. if 'noLimit' in fl else .8
    for _ in range(1 if 'one' in fl else 2 if 'two' in fl else 4):
        for i in range(g.shape[-1]):
            v=g[...,i]-(gram[...,i,:]*w).sum(-1)
            w[...,i]=np.maximum(0,w[...,i]+v/gram[...,i,i])
        w*=limit/np.maximum(limit,w.sum(-1,keepdims=True))
    return w

def weights(ps,y,t,hs,d,arms):
    D,F,*aux=ps
    ans=np.zeros(((len(D)+11)//12,len(hs),len(arms),2,7))
    for anchor,part in [('both',.75),('single',1.)]:
        base=.75*D+.25*F if anchor=='both' else D
        for blocks in (3,2,1):
            live=[(q,f.split('+')) for q,(name,key,f,_) in enumerate(arms) if key==anchor and (1 if 'startOnly' in f else 2 if 'noMid' in f else 3)==blocks]
            if not live:continue
            a,m,c,v,num=moments(base,aux,y,t,hs,d,blocks)
            for q,fl in live:
                r=ans[:,:,q]
                ix=[i for i,k in enumerate('RPK') if 'no'+k not in fl]
                z=c if 'noNear' in fl else v if 'nearOnly' in fl else a
                count=num if 'nearOnly' in fl else m
                z=z[:,:,int('noRobust' not in fl)]
                z=z[:,:,2:] if 'unified' in fl else z[:,:,:2]
                if 'noSpans' in fl:
                    count=count.sum(1,keepdims=True);z=z.sum(1,keepdims=True)
                if len(ix)!=3:
                    zl=ix+[3]; z=z[...,zl,:][...,zl]
                w=solve(z,fl)
                if 'noShrink' not in fl:w*=(count/(count+32))[...,None,None]
                r[...,[2+i for i in ix]]=w
                left=1-r[...,2:].sum(-1)
                r[...,0]=part*left
                r[...,1]=(1-part)*left
    assert ans.min()>=-1e-12 and np.max(abs(ans.sum(-1)-1))<1e-9
    return ans
