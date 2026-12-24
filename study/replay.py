"""Small deterministic replay against the previous release, with optional real examples."""
import numpy as np, torch, sys, time, json, csv, hashlib, argparse
from pathlib import Path
from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evoworld_lean import EvoWorldLean, TASKS
from evoworld_lean.__main__ import load_data,metrics
torch.set_num_threads(1)

def replay(n):
    m=EvoWorldLean(n); t=m.first
    x=load_data(Path(paths[n])).astype('f')
    y=m._scale(torch.as_tensor(x))
    saved=np.load(args.ref/(n+'.npz'))
    N=len(saved['hsh'])
    same=0;gap=0.
    for j in range(N):
        result=m.start(x[:t]) if j==0 else m.update(x[t+j-1])
        assert m.origin==t+j
        z=m.standardized
        same+=int(hashlib.sha256(z.tobytes()).hexdigest()==saved['hsh'][j])
        gap=max(gap,max(float(np.abs(metrics(z[:h].T-y[:,t+j:t+j+h])-saved['metrics'][k,j]).max()) for k,h in enumerate(m.horizons)))
        if n=='ETTh1' and j==120:
            # Predetermined example. No choice based on forecast error.
            ids=np.arange(336);last=m.origin
            tab=np.stack([ids+1,y[-1,last+ids],z[ids,-1]],axis=1)
            np.savetxt(args.out/'example.csv',tab,delimiter=',',header='lead,truth,prediction',comments='')
    print(n,N,same,gap,flush=True)
    return (n,N,same,gap)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--ref',type=Path,default=Path('evidence/live'))
    p.add_argument('--out',type=Path,default=Path('check'))
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    paths=json.loads(args.paths.read_text())
    order=['Traffic','Electricity','ETTh1','PEMS08','PEMS03','ETTh2','ETTm1','ETTm2','Weather']
    if args.workers==1:results=list(map(replay,order))
    else:
        with get_context('fork').Pool(args.workers) as pool:results=pool.map(replay,order,chunksize=1)
    with (args.out/'replay.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['task','origins','hash_match','max_metric_gap']);w.writerows(results)
    assert sum(r[1] for r in results)==376 and max(r[3] for r in results)<1e-5

