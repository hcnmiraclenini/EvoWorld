"""Rebuild released Dual and FirstLag forecasts without importing stored decisions."""
import sys,json,hashlib,numpy as np,time,multiprocessing as mp,torch
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent/'ensemble_release_20261223'
sys.path.insert(0,str(E/'repo'))
from ew_ensemble.__main__ import load_data
from ew_ensemble.experts import Experts
from ew_ensemble.predictors import forecast
from ew_ensemble.backtest import Replay,route,combine,observed,delayed,context
torch.set_num_threads(1)
spec=json.loads((E/'repo/reports/datasets.json').read_bytes())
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
    path=D/'data'/f'{n}.{start}.{end}.npy'
    assert not path.exists()
    mem=np.lib.format.open_memmap(path,'w+','float32',shape=shape)
    cap=max(1,3700000//(len(d.ids)*d.h))
    for l in range(start,end,cap):
        r=min(l+cap,end)
        a,z=replay.read(l,r)
        q=context(d,a,z,l,r)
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
    mem.flush()
    return lr
def execute(f):
    with mp.get_context('fork').Pool(count) as pool:
        return pool.map(f,slices)
if __name__=='__main__':
    for n in sys.argv[1:]:
        start=time.time()
        meta=spec[n]
        model=Experts(n,E/'repo/weights')
        source=json.loads((E/'paths.local.json').read_bytes())[n]
        raw=torch.tensor(load_data(source)[:meta['end_test']],dtype=torch.float32)
        x=(raw-model.p['mu'])/model.p['std']
        assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==meta['scaled_sha256']
        with open(D/'data'/f'{n}.x.npy','xb') as fo:np.save(fo,x.T.contiguous().numpy())
        files=[E/'fast'/f'{n}.npy'] if n in ('Traffic','Electricity') else sorted((E/'work').glob(n+'.[0-9].npy'))
        replay=Replay(model,raw,meta['first'],files)
        with np.load(E/'review'/f'{n}.npz') as z:
            assert list(z['names'])==replay.names and np.array_equal(z['origins'],replay.d.ids.numpy())
            stats={h:z['all_'+str(h)] for h in model.hs}
        which=np.array([route(replay.names,stats,k)[1] for k in ('Dual','FirstLag')])
        c=model.d.c
        count=min(c,12)
        slices=[(c*i//count,c*(i+1)//count) for i in range(count)]
        print(n,'route',time.time()-start,flush=True)
        replay.merge([{k:torch.from_numpy(x) for k,x in s.items()} for s in execute(pooled)])
        print(n,'pool',time.time()-start,flush=True)
        assert execute(render)==slices
        with open(D/'audit'/f'{n}.json','x') as g:json.dump(dict(n=n,c=c,hs=model.hs,t=meta['first'],day=model.d.day,secs=time.time()-start,files=slices),g)
        print(n,'done',time.time()-start,flush=True)
