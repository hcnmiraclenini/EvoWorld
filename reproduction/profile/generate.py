"""Recompute Dual candidates from the local raw panel, then reconstruct causal route scores."""
from runtime import *
configure()
import argparse
import json
import hashlib
import multiprocessing as mp
import sys
import time
import numpy as np
import torch
from ew_ensemble.__main__ import load_data
from ew_ensemble.experts import Experts
from ew_ensemble.batch import generate
from ew_ensemble.corrections import corrections
from ew_ensemble.backtest import Replay,route
torch.set_num_threads(1)
spec = json.loads((D/'reports/datasets.json').read_bytes())
parts = dict(ETTh1=1,ETTh2=1,ETTm1=2,ETTm2=2,Weather=3,PEMS03=4,PEMS08=2,Traffic=1,Electricity=1)
wide = {'Traffic','Electricity'}

def read_raw(n, ex):
    info = spec[n]
    path = local(json.loads(local('study/paths.example.json').read_bytes())[n])
    if not path.is_file() or path.resolve().parent != ROOT/'data' or path.is_symlink():
        raise ValueError(path)
    raw = torch.tensor(load_data(path)[:info['end_test']],dtype=torch.float32)
    x = (raw-ex.p['mu'])/ex.p['std']
    h = hashlib.sha256(x.numpy().tobytes()).hexdigest()
    if h != info['scaled_sha256'] or ex.p['cold_start'] != info['first']:
        raise ValueError(f'Wrong task or input for {n}: {h}')
    print(n,'normalized data verified',h,flush=True)
    return raw

def produce(args):
    lo,hi,path=args
    generate(ex,raw,lo,hi,path)
    corrections(ex,raw,lo,path)
    print(n,'generated',lo,hi,flush=True)

def pooled(lr):
    return {k:z.numpy() for k,z in replay.pool_sum(lr).items()}

def scored(lr):
    return replay.channel_scores(lr)

def compute(func,items,workers):
    if workers == 1:
        return list(map(func,items))
    with mp.get_context('fork').Pool(workers) as pool:
        return pool.map(func,items,chunksize=1)

def main():
    global n,ex,raw,replay
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=spec)
    ap.add_argument('stage',choices=['generate','review'])
    ap.add_argument('--cuda',action='store_true')
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    n=args.task
    device='cuda' if args.cuda else 'cpu'
    if args.cuda:
        if n not in wide or args.stage != 'generate':
            ap.error('CUDA only for Traffic/Electricity generation')
        torch.cuda.set_per_process_memory_fraction(.48)
    t=time.monotonic()
    ex=Experts(n,D/'weights',device)
    raw=read_raw(n,ex)
    first=spec[n]['first']
    stop=len(raw)-min(ex.hs)+1
    files=[RUN/'work'/f'{n}.{i}.npy' for i in range(parts[n])]
    ready=RUN/'work'/f'{n}.ready'
    if args.stage=='generate':
        if any(p.exists() for p in files) or ready.exists():
            raise FileExistsError('Candidate data already exist for '+n)
        edges=[first+(stop-first)*i//len(files) for i in range(len(files)+1)]
        jobs=[(edges[i],edges[i+1],path) for i,path in enumerate(files)]
        compute(produce,jobs,min(args.workers,len(files)))
        ready.write_text(json.dumps(dict(task=n,first=first,stop=stop,edges=edges,device=device)))
    else:
        if not ready.is_file():
            raise ValueError('Run generate first')
        replay=Replay(ex,raw,first,files)
        count=min(args.workers,ex.d.c)
        slices=[(ex.d.c*i//count,ex.d.c*(i+1)//count) for i in range(count)]
        replay.merge([{k:torch.from_numpy(z) for k,z in v.items()} for v in compute(pooled,slices,count)])
        print(n,'pooled',time.monotonic()-t,flush=True)
        stats=replay.collect(compute(scored,slices,count))
        payload={'names':np.array(replay.names),'origins':replay.d.ids.numpy()}
        for h,z in stats.items():
            if not np.isfinite(z).all(): raise ValueError('nonfinite '+str(h))
            payload['all_'+str(h)]=z
        for k in ['Dual','FirstLag']:
            vals,seq=route(replay.names,stats,k)
            payload[k]=np.array(seq)
            for h,z in vals.items():payload[k+'_'+str(h)]=z
            print(n,k,np.stack([z.mean(0) for z in vals.values()]).mean(0),flush=True)
        with open(RUN/'review'/f'{n}.npz','xb') as f:np.savez(f,**payload)
        (RUN/'review'/f'{n}.ready').write_text(json.dumps(dict(task=n,workers=count)))
    print(n,args.stage,'complete',time.monotonic()-t,flush=True)

if __name__=='__main__':main()
