from bank import *
from seasonal_net import *
from robust import *
from multiprocessing import Pool
import ctypes as ct
from functools import lru_cache
lib=ct.CDLL(str(D/'score7.so'))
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
def run(item):
 n,l,r=item;ts=time.time()
 info=spec[n];hs=spans(n);d=day[n];a=info['end_train'];t=info['first'];N=info['end_test']-t-hs[0][-1]+1
 j=np.arange(t,t+N)
 x=np.load(D/'data'/f'{n}.x.npy','r')
 f=np.load(D/'stats'/f'{n}.fit.npz')
 g=np.load(D/'stats'/f'{n}.cal.npz')
 assert f['train_sha']==hashlib.sha256(x[:,:a].tobytes()).hexdigest()
 shared=f['shared'];personal=f['personal'];K=g['K'][l:r];models=loadQ(n)
 pred=np.load(D/'data'/f'{n}.{l}.{r}.npy','r')
 out=np.zeros((len(hs),N,len(arms),6))
 route=np.zeros((len(hs),len(arms),2,7))
 assert pred.shape==(r-l,2,N,hs[-1][-1])
 for c in range(l,r):
    y=x[c];dual,lag=pred[c-l]
    aux=bank(y,j,d,a,hs,shared,personal[c],K[c-l])
    aux=(*aux,qpred(models,History(y[None],a,d,hs[-1][-1]),c,j),profile(y,j,d,hs[-1][-1]))
    p=[dual,lag]+[np.ascontiguousarray(u,dtype=np.float32) for u in aux]
    w=adaptive(n,dual,lag,p[2:],y,t)
    route+=w.mean(0)
    score(out,p,y[t:],w,hs)
    if c==l:
        test=checks(n,c,t,y,a,hs,d,shared,personal[c],K[c-l],models,p,w,out)
 assert np.isfinite(out).all()
 with open(D/'second'/f'{n}.{l}.npz','xb') as f:
    np.savez(f,metrics=out,route=route,tests=test,count=r-l,sec=time.time()-ts)
 print(n,l,r,round(time.time()-ts,1),test,flush=True)
if __name__=='__main__':
 jobs=[(n,l,r) for n in (sys.argv[1:] or list(spec)) for l,r in read(D/'audit'/f'{n}.json')['files'] if not (D/'second'/f'{n}.{l}.npz').exists()]
 with Pool(14) as pool:pool.map(run,jobs,chunksize=1)
