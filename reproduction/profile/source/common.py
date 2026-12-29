from pathlib import Path
import numpy as np, json, csv, hashlib, time, sys, os
D=Path(__file__).resolve().parent
E=D.parent/'ensemble_release_20261223'
M=D.parent/'mae9_20261223';T=D.parent/'trust9_20261223'
def read(p):return json.loads(Path(p).read_bytes())
def save(p,v):
 with open(p,'x') as f:json.dump(v,f,indent=2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def write(p,rows):
 with open(p,'x',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
spec=read(E/'repo/reports/datasets.json')
day=dict(ETTh1=24,ETTh2=24,ETTm1=96,ETTm2=96,Weather=144,Traffic=24,Electricity=24,PEMS03=288,PEMS08=288)
cols='level12 wave12 MAE MSE levelH waveH'.split()
def valdata(n):
 info=spec[n];b=info['end_val'];a=info['end_train']
 p=M/'cache'/next(r['val'] for r in table(M/'audit.csv') if r['task']==n)
 ip=p/'val_ids.npy';ids=np.load(ip)
 A=np.load(p/'val.npy','r');data=[];pos=0
 for f in sorted((T/'cache').glob(f'{n}.val.*.json'),key=lambda f:read(f)['lo']):
    j=read(f)
    assert j['lo']==pos and j['ids']==sha(ip) and j['lock']==sha(M/'locks'/f'{n}.json')
    data.append(np.load(f.with_suffix('.npy'),'r')[0]);pos=j['hi']
 assert pos==len(ids)==len(A) and ids.min()>=a and ids.max()+min(info['horizons'])<=b
 delta=np.concatenate(data)
 assert A.shape==delta.shape
 return ids,(A+.60*delta).transpose(1,0,2).copy()
def series(n,limit):
 file=D/'data'/f'{n}.x.npy'
 if file.is_file():return np.load(file,'r')[:,:limit].copy()
 return np.load(E.parent/'paired_value_20261222/data'/f'{n}.npz')['x'][:limit].T.copy()
def parts(y):
 z=y.reshape(*y.shape[:-1],-1,12)
 m=z.mean(-1,keepdims=True)
 return m,z-m
def spans(n):
 hs=spec[n]['horizons'];return list(zip([0]+hs,hs))
