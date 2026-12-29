"""Training-only annual fit, shared normalized multi-resolution direct ridge,
and channel-specific seasonal regression. All lag references are negative."""
from common import *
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
def fit(n):
 start=time.time()
 a=spec[n]['end_train'];d=day[n];hs=spans(n);H=hs[-1][1]
 x=series(n,a);assert x.shape==(spec[n]['columns'],a)
 shared=train_shared(x,a,d,H)
 per=[train_individual(u-annual(u,a,d,H)[:a],d,hs) for u in x]
 with open(D/'stats'/f'{n}.fit.npz','xb') as f:np.savez(f,shared=shared,personal=per,train_sha=hashlib.sha256(x.tobytes()).hexdigest())
 print(n,shared.shape,len(per),time.time()-start,flush=True)
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(4) as pool:pool.map(fit,sys.argv[1:] or list(spec))
