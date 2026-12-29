"""Offline check of bundled experiment tables. Requires only Python 3.8+."""
from pathlib import Path
import csv,io,json,zipfile,math,hashlib
from collections import defaultdict
from statistics import fmean
here=Path(__file__).resolve().parent
base=here.parent
data=base/'数据'
inp=here/'输入'
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def eq(a,b,eps=1e-11):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=eps):
        raise ValueError(f'mismatch {a} versus {b}')
def mean(x,k):return fmean(float(r[k]) for r in x)
def check(flag,msg):
    if not flag:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
metrics=['MSE','MAE','level12','wave12']
cfg=json.loads((inp/'datasets.json').read_text('utf-8'))
names=list(cfg)
nwindows={(t,h):v['end_test']-v['first']-h+1 for t,v in cfg.items() for h in v['horizons']}
check(len(nwindows)==30 and sum(nwindows.values())==191596,'expected horizons')
with zipfile.ZipFile(here/'历史逐长度.csv.zip') as z:
    obs=list(csv.DictReader(io.TextIOWrapper(z.open('历史逐长度.csv'),encoding='utf-8-sig')))
def key(r):return r['source'],r['arm']
by=defaultdict(lambda:defaultdict(list))
for r in obs:
    t,h=r['task'],int(r['H'])
    eq(nwindows[t,h],r['origins'])
    eq(r['MSE'],float(r['level12'])+float(r['wave12']),1e-10)
    by[key(r)][t].append(r)
sums=rows(data/'历史配置总览.csv')
check(len(by)==len(sums)==347 and len(obs)==10410,'history size')
each={(r['source'],r['arm'],r['task']):r for r in rows(here/'历史各任务均值.csv')}
for r in sums:
    q=by[key(r)]
    for t in names:
        check(sorted(int(b['H']) for b in q[t])==cfg[t]['horizons'],t+' horizon')
        for k in metrics:eq(each[(*key(r),t)][k],mean(q[t],k))
    for k in metrics:eq(r[k],fmean(mean(q[t],k) for t in names))
lean=next(r for r in rows(data/'九任务版本汇总.csv') if r['version']=='Lean')
lower=[r for r in sums if r['source']=='Prune' and all(float(r[k])<float(lean[k]) for k in metrics[:2])]
check(len(lower)==50 and {key(r) for r in lower}=={key(r) for r in rows(data/'优于Lean的50组配置.csv')},'lower records')
check(min(sums,key=lambda r:float(r['MSE']))['arm']=='both_withoutAbsolute_noNear+rank16+two+noLimit','min MSE')
print('History OK: 347 x 30 settings, 50 Prune rows below Lean in both metrics')
cross=rows(data/'横向逐长度.csv')
avg={r['dataset']:r for r in cross if r['H']=='Avg.'}
detail={(r['dataset'],int(r['H'])):r for r in cross if r['H']!='Avg.'}
check(set(detail)==set(nwindows),'cross lengths')
for t,z in by[key(lean)].items():
    for r in z:
        for k in metrics[:2]:eq(detail[t,int(r['H'])]['EvoWorld_'+k],r[k])
for r in rows(base/'EvoWorld横向比较结果数据.csv'):
    for m,v in list(r.items())[2:]:
        k=m+'_'+r['metric'];t=r['dataset']
        eq(v,avg[t][k])
        if t in names:eq(v,mean([d for (ds,h),d in detail.items() if ds==t],k))
        else:eq(v,mean([avg[x] for x in names[:7 if t=='七组等权' else 9]],k))
for rec in rows(data/'PEMS逐起点比较.csv'):
    t=rec['task']
    j=json.loads((inp/(t+'.json')).read_text())
    pairs=rows(inp/(t+'_origins.csv'))
    check([int(x['origin']) for x in pairs]==list(range(cfg[t]['first'],cfg[t]['end_test']-47)),t+' origins')
    check(j['scaled_sha256']==cfg[t]['scaled_sha256'] and sha(inp/('ConDyGNet_'+t+'_test.log'))==j['test_log_sha256'],'input fingerprints')
    for i,k in enumerate(metrics[:2]):
        for m,a in [('Lean','EvoWorld'),('ConDyGNet','ConDyGNet')]:
            eq(mean(pairs,m+'_'+k),avg[t][a+'_'+k])
        eq(j['historical_cpu'][i],j['archived'][i],1e-6)
        eq(j['Lean_stride12'][i],mean(pairs[:12*j['old_count']:12],'Lean_'+k))
    n=sum(all(float(r['Lean_'+k])<float(r['ConDyGNet_'+k]) for k in metrics[:2]) for r in pairs)
    eq(n,rec['Lean_lower_both']);eq(n/len(pairs),rec['both_fraction'])
    print(f'{t} OK: {n}/{len(pairs)} windows lower in both metrics')
vpt=rows(data/'动力系统VPT.csv')
for name in ['Lorenz-63','Rössler']:
    u=[r for r in vpt if r['system']==name]
    check(len(u)==5 and all(float(r['field'])>float(r['main'])>float(r['direct']) for r in u),'VPT order')
    for k in ['direct','main','field','field_direct']:
        eq(u[-1][k],mean(u[:4],k))
        for a,b,c in zip(u[:4],[x for x in rows(inp/'current_vpt.csv') if x['dataset']==('Lorenz' if name=='Lorenz-63' else 'Rossler')],[x for x in rows(inp/'r2_vpt.csv') if x['dataset']==('Lorenz' if name=='Lorenz-63' else 'Rossler')]):
            eq(a[k],b[k]);eq(b[k],c[k])
print('VPT and cross tables OK')
