"""Compare full precision runs and published table entries without pooling unlike settings."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'
P=ROOT/'reports'
def read(p):
    with (E/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with (P/p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
spec=json.loads((ROOT/'evoworld_lean/datasets.json').read_bytes())
tasks=list(spec)
assert len(tasks)==9
metrics=['MSE','MAE','level12','wave12']
local=['Linear96','Linear720','NLinear96','NLinear720']
series=['TStruct','DUET','PhaseFormer','CycleNet','GTR','TimeEmb','TQNet','PatchTST','DLinear','MS-FLOW','CARNet','PAMNet','VLBM','CvLoss','iTransformer','PRELUDE']
pub=read('public.csv')
def key(r):return (r['task'],r['H'])
def numeric(r):return np.array([float(r['MSE']),float(r['MAE'])])
A={key(r):np.array([float(r['pruned_'+k]) for k in metrics]) for r in read('ablation/compare30.csv')}
assert len(A)==30
B={};types={};counts={}
for m in local:
    s='NLinear' if m.startswith('N') else 'Linear'
    for r in read(s+'.csv'):
        if s+r['L']!=m:continue
        n,h=key(r)
        count=spec[n]['end_test']-spec[n]['first']-int(h)+1
        assert int(r['origins'])==count and int(r['first'])==spec[n]['first']
        assert int(r['last'])+int(h)==spec[n]['end_test']
        assert int(r['train_windows'])+int(r['L'])+int(h)-1==spec[n]['end_train']
        B[n,h,m]=numeric(r);types[n,h,m]='same_origins';counts[n,h]=count
assert sum(counts.values())==191596
for r in pub:
    n,h=key(r);m=r['method']
    assert (n,h,m) not in B
    B[n,h,m]=numeric(r);types[n,h,m]=r['source']
    if h=='48':
        B[n,'Avg',m]=numeric(r);types[n,'Avg',m]=r['source']
for n,d in spec.items():
    hs=[str(h) for h in d['horizons']]
    A[n,'Avg']=np.mean([A[n,h] for h in hs],0)
    for m in local:
        B[n,'Avg',m]=np.mean([B[n,h,m] for h in hs],0)
        types[n,'Avg',m]='same_origins'
for n,h in A:
    rivals=[m for m in series if (n,h,m) in B]
    scores=np.stack([B[n,h,m] for m in rivals])
    source='/'.join('+'.join(rivals[j] for j in np.flatnonzero(s==s.min())) for s in scores.T)
    B[n,h,'Envelope']=scores.min(0);types[n,h,'Envelope']=source
def code(x,y):
    a,b=x[:2]<y
    return 'both' if a and b else 'MSE' if a else 'MAE' if b else 'neither'
def win(n,h,m):return code(A[n,h],B[n,h,m])
def make():
    rows=[];allrows=[]
    for n,h in A:
        x=A[n,h]
        row=dict(task=n,H=h,origins=counts.get((n,h),''),**dict(zip(metrics,x)))
        for m in ['Envelope']+series+local:
            if (n,h,m) not in B:continue
            y=B[n,h,m]
            row[m+'_MSE'],row[m+'_MAE']=y
            allrows.append(dict(task=n,H=h,rival=m,Lean_MSE=x[0],Lean_MAE=x[1],MSE=y[0],MAE=y[1],result=code(x,y),
                pct_MSE=(x[0]/y[0]-1)*100,pct_MAE=(x[1]/y[1]-1)*100,
                margin_both=bool(np.all(x[:2]<y-(0 if m in local else .0005))),source=types[n,h,m]))
        row['envelope_sources']=types[n,h,'Envelope'];row['envelope_result']=win(n,h,'Envelope')
        rows.append(row)
    cols=list(dict.fromkeys(k for r in rows for k in r))
    write('comparison.csv',[{k:r.get(k,'') for k in cols} for r in rows])
    write('pairs.csv',allrows)
    summary=[]
    for m in ['Envelope']+series+local:
        for tp in ['task','horizon','48','96','192','336','720']:
            rs=[r for r in allrows if r['rival']==m and ((tp=='task' and r['H']=='Avg') or (tp=='horizon' and r['H']!='Avg') or tp==r['H'])]
            if not rs:continue
            summary.append(dict(method=m,group=tp,n=len(rs),MSE_lower=sum(r['Lean_MSE']<r['MSE'] for r in rs),
                MAE_lower=sum(r['Lean_MAE']<r['MAE'] for r in rs),both=sum(r['result']=='both' for r in rs),both_margin=sum(r['margin_both'] for r in rs)))
    write('summary.csv',summary)
    return summary
def audit():
    # Per-origin arrays are ordered MSE, MAE, level12, wave12. Never treat 191596 rows as independent tests.
    rows=[]
    for n in tasks:
        with np.load(E/'origins'/(n+'.npz')) as z:
            for h0 in spec[n]['horizons']:
                h=str(h0); ref=z[h+'_Lean']
                np.testing.assert_allclose(ref.mean(0),A[n,h],rtol=0,atol=1.e-11)
                assert len(ref)==counts[n,h]
                for m in local:
                    y=z[h+'_'+m]
                    np.testing.assert_allclose(y.mean(0)[:2],B[n,h,m],rtol=0,atol=1.e-11)
                    delta=y-ref
                    for k,met in enumerate(metrics):
                        rows.append(dict(task=n,H=h,method=m,metric=met,Lean=ref[:,k].mean(),rival=y[:,k].mean(),
                            gain=delta[:,k].mean(),share_lower=np.mean(delta[:,k]>0),first_half_gain=delta[:len(delta)//2,k].mean(),second_half_gain=delta[len(delta)//2:,k].mean()))
    write('paired.csv',rows)
    assert (ROOT/'study/datasets.json').read_bytes()==(ROOT/'evoworld_lean/datasets.json').read_bytes()
    assert all(r['origins']==r['hash_match'] for r in read('replay.csv'))
    assert sum(int(r['origins']) for r in read('replay.csv'))==376
    for r in read('ablation/compare9.csv'):
        np.testing.assert_allclose(A[r['task'],'Avg'],[float(r['pruned_'+k]) for k in metrics],atol=1.e-12,rtol=0)
    for line in (ROOT/'weights.sha').read_text().splitlines():
        h,fn=line.split('  ',1)
        assert hashlib.sha256((ROOT/fn).read_bytes()).hexdigest()==h,fn
if __name__=='__main__':
    audit()
    print('method group n mse mae both both_margin')
    for row in make():
        if row['group'] in ['task','horizon']:print(*row.values())

