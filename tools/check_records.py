"""Full-table guard check. This script never changes a model or routes a prediction."""
from compare import *
from explore import versions
table=read('ablation/all.csv')
assert len(table)==len({r['arm'] for r in table})==132
def lowest(rows,metric='MSE'):
    return min(rows,key=lambda r:float(r[metric]))
base=next(r for r in table if r['arm']=='both_base')
guarded=[r for r in table if all(float(r[m])<=float(base[m])+1e-12 for m in metrics)]
one=[r for r in guarded if r['policy']=='single']
stable=[r for r in one if float(r['max_task_pct'])<=.25 and float(r['max_horizon_pct'])<=.50]
assert all((r in stable)==(r['strict']=='True') for r in one)
chosen=[lowest(stable),lowest(one),lowest(guarded),lowest(table),lowest(table,'MAE')]
assert chosen[0]['arm']==json.loads((ROOT/'configuration.json').read_bytes())['name']
rows=[]
for (title,vals),row in zip(versions().items(),chosen):
    x=np.mean([vals[t,'Avg'] for t in tasks],axis=0)
    np.testing.assert_allclose(x,[float(row[m]) for m in metrics],atol=1e-12,rtol=0)
    for ds,h in A:
        q=vals[ds,h]
        assert abs(q[0]-q[2]-q[3])<1e-10
    for rival in ('Envelope','CARNet','MS-FLOW','TStruct'):
        for avg in [True,False]:
            pairs=[(v[:2],B[n,h,rival]) for (n,h),v in vals.items() if (h=='Avg')==avg and (n,h,rival) in B]
            win_count=sum(int(np.all(x1<x2)) for x1,x2 in pairs)
            rows.append(dict(version=title,arm=row['arm'],**dict(zip(metrics,x)),rival=rival,
                        group='task' if avg else 'horizon',both=win_count,n=len(pairs)))
    print(title,x,[(r['rival'],r['both'],r['n']) for r in rows[-8::2]])
write('record_check.csv',rows)
for tag in ['constrained','mse','single']:
    audit=read('records/'+tag+'_live.csv')
    assert sum(int(r['origins']) for r in audit)==376
    assert all(float(r['max_abs_metric_gap'])<(1.2e-4 if r['task']=='PEMS08' else 1e-5) for r in audit)
print('Recorded archives checked. Guarded single-policy rows:',len(one))

