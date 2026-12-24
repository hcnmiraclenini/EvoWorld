"""Shared LTSF NLinear architecture. OLS optimizer, fitted independently for each horizon.
Command supplied in the study README. No dependency on a previously fitted Linear model.
"""
from pathlib import Path
import numpy as np, json, hashlib, argparse, csv, time
from multiprocessing import get_context
from numpy.lib.stride_tricks import sliding_window_view as windows
def normal(x,L,H):
    # Z stacks all overlapping [context,target] rows. Form Z'Z by the identity
    # G[i+1,j+1]-G[i,j]=sum_c x[c,N+i]x[c,N+j]-x[c,i]x[c,j].
    c,a=x.shape; w=L+H; N=a-w+1
    assert N>0
    gram=np.empty((w,w))
    width=1<<(2*a-1).bit_length()
    corr=np.zeros(width//2+1,dtype='complex128')
    for b in range(0,c,20):
        z=x[b:b+20]
        corr+=(np.fft.rfft(z[:,:N],width).conj()*np.fft.rfft(z,width)).sum(0)
    gram[0]=np.fft.irfft(corr,width)[:w]
    tail=x[:,N:];first=x[:,:w-1]
    e=tail.T@tail-first.T@first
    for k in range(1,w):gram[k,k:]=gram[k-1,k-1:-1]+e[k-1,k-1:]
    g=np.triu(gram);g+=np.triu(gram,1).T
    sm=np.r_[0.,x.sum(0).cumsum()]
    mu=(sm[N:]-sm[:w])/(N*c)
    return g,mu,N*c
def fit(x,L,H):
    g,m,n=normal(x,L,H)
    g-=np.outer(m,m)*n
    # Subtract the last observed value from both inputs and outputs.
    k=L-1
    g=g-g[:,k,None]-g[None,k,:]+g[k,k]
    m=m-m[k]
    A,B=g[:k,:k],g[:k,L:]
    W,_,rank,sv=np.linalg.lstsq(A,B,rcond=None)
    assert rank==k
    bias=m[L:]-m[:k]@W
    err=np.max(abs(A@W-B))/np.max(abs(B))
    assert err<1e-8
    W=np.vstack([W,1.-W.sum(0)]) # fold restoration of the last level into an affine map
    return W,bias,sv[0]/sv[-1],err
def check():
    x=np.random.default_rng(251).normal(size=(5,338))+1.0
    for L,H in [(8,16),(96,48),(120,120)]:
        z=windows(x,L+H,axis=1).reshape(-1,L+H)
        g,m,n=normal(x,L,H)
        assert n==len(z)
        np.testing.assert_allclose(g,z.T@z,atol=1e-9,rtol=1e-10)
        W,b,_,_=fit(x,L,H)
        v=z-z[:,L-1:L]
        X=np.c_[v[:,:L-1],np.ones(len(z))]
        direct=np.linalg.lstsq(X,v[:,L:],rcond=None)[0]
        np.testing.assert_allclose(z[:,:L]@W+b,X@direct+z[:,L-1:L],atol=1e-10,rtol=1e-10)
def get_x(n,cfg):
    if args.cache:
        x=np.load(Path(args.cache)/(n+'.x.npy'),mmap_mode='r')
    else:
        import sys, torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from evoworld_lean.__main__ import load_data,WEIGHTS
        p=torch.load(WEIGHTS/(n+'.pt'),weights_only=True,map_location='cpu')
        raw=torch.tensor(load_data(Path(json.loads(Path(args.paths).read_text())[n]))[:cfg['end_test']],dtype=torch.float32)
        x=((raw-p['mu'])/p['std']).T.contiguous().numpy()
    assert x.shape==(cfg['columns'],cfg['end_test'])
    assert hashlib.sha256(x.T.tobytes()).hexdigest()==cfg['scaled_sha256']
    return x
def run(job):
    n,L,H=job;cfg=spec[n];start=time.time()
    x=get_x(n,cfg)
    a,t,end=cfg['end_train'],cfg['first'],cfg['end_test']
    W,b,cond,err=fit(x[:,:a].astype('d'),L,H)
    N=end-H-t+1
    scores=np.zeros((N,4))
    # Analogue of a shared Linear(L,H) applied independently to every variable
    cap=max(1,4500000//(N*(H+L)))
    for i in range(0,len(x),cap):
        z=windows(x[i:i+cap,t-L:end],L+H,axis=1)
        u=np.ascontiguousarray(z[:,:,:L],dtype='d').reshape(-1,L)
        pred=(u@W+b).reshape(len(z),N,H)
        if i==0:
            for j in [0,N//2,N-1]:
                np.testing.assert_allclose(pred[0,j],x[0,t+j-L:t+j].astype('d')@W+b,atol=1e-9)
        e=pred-z[:,:,L:]
        m=np.square(e).mean(2)
        level=np.square(e.reshape(len(z),N,-1,12).mean(3)).mean(2)
        scores+=np.stack([m,np.abs(e).mean(2),level,m-level],2).sum(0)
    scores/=len(x)
    assert np.isfinite(scores).all() and np.max(abs(scores[:,0]-scores[:,2]-scores[:,3]))<1e-9
    values=scores.mean(0)
    path=out/f'{n}_{L}_{H}.npz'
    with path.open('xb') as f:np.savez(f,per_origin=scores,W=W,bias=b)
    rec=dict(task=n,L=L,H=H,first=t,last=end-H,origins=N,train_windows=a-L-H+1,columns=len(x),MSE=values[0],MAE=values[1],level12=values[2],wave12=values[3],normal_residual=err,condition=cond,seconds=time.time()-start)
    print(n,L,H,*values[:2],round(rec['seconds'],2),flush=True)
    return rec
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    gp=parser.add_mutually_exclusive_group(required=True)
    gp.add_argument('--cache');gp.add_argument('--paths')
    parser.add_argument('--out',default='normalized');parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    spec=json.loads(Path(__file__).with_name('datasets.json').read_bytes())
    check()
    jobs=[(n,L,h) for n,c in spec.items() for L in [96,720] for h in c['horizons']]
    jobs.sort(key=lambda x:-spec[x[0]]['columns']*x[1]*x[2])
    if args.workers==1:res=list(map(run,jobs))
    else:
        with get_context('fork').Pool(args.workers) as pool:res=pool.map(run,jobs,chunksize=1)
    with (out/'matched.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(res[0]));writer.writeheader();writer.writerows(res)
