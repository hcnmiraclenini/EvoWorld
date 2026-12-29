from policy import *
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
