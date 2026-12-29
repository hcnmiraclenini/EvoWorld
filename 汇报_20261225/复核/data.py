"""Rebuild the experiment tables from archived measurements. Requires pandas and numpy.
    python data.py --root /path/to/时序系统调研 --inputs ./输入 --out ./重建
"""
from pathlib import Path
import argparse, json, zipfile, hashlib, re
import numpy as np
import pandas as pd

def read(f):
    return pd.read_csv(f,encoding='utf-8-sig',float_precision='round_trip')
def save(df,p):
    p.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(p,index=False,encoding='utf-8-sig',lineterminator='\n')
def eq(x,y,atol=1e-11):
    np.testing.assert_allclose(np.array(x,dtype=float),np.array(y,dtype=float),rtol=0,atol=atol)
def aggregate(df):
    return df.groupby(['source','arm','task'],sort=False)[metrics].mean().reset_index()
def macro(df):
    return df.groupby(['source','arm'],sort=False)[metrics].mean().reset_index()

metrics=['MSE','MAE','level12','wave12']
models=['EvoWorld','ConDyGNet','TimeFilter','DUET','SOFTS','Leddam','iTransformer','PatchTST','DLinear']
datasets=['ETTh1','ETTh2','ETTm1','ETTm2','Weather','Electricity','Traffic','PEMS03','PEMS08']
sources={'FullOutput':'full_output9_20261222/scores.csv','MAE9':'mae9_20261223/horizons.csv','Trust9':'trust9_20261223/steps.csv','Solo':'solo_evolve9_20261223/lengths.csv','StateTrust':'state_trust9_20261223/lengths.csv','Lag1':'dual_lag_lab_20261223/lengths.csv','Lag2':'dual_lag_lab_20261223/lengths2.csv','Soft':'Soft-Structure-Ablation-v1/tables/lengths.csv','Unified':'EvoWorld-Unified-20261224/tables/scores.csv'}
def main(root,inputs,out,local=False,history_only=False):
    e=root/('e' if local else 'EvoWorld-20261224')
    h=root/('h' if local else 'EvoWorld-history')
    data=out/'数据'; proof=out/'复核'
    for folder in [out,data,proof]:folder.mkdir(parents=True,exist_ok=True)
    spec=json.loads((e/'evoworld_lean/datasets.json').read_text())
    lean_arm=json.loads((e/'configuration.json').read_text())['name']
    ref=read(e/'reports/comparison.csv')
    lean=ref[ref.H!='Avg'][['task','H','origins']+metrics].copy()
    lean[['H','origins']]=lean[['H','origins']].astype(int)
    assert len(lean)==30 and lean.origins.sum()==191596
    assert list(lean.task.unique())==datasets
    for r in lean.itertuples():
        assert r.origins==spec[r.task]['end_test']-r.H+1-spec[r.task]['first']
    check=lean.groupby('task',sort=False)[metrics].mean()
    eq(check,ref[ref.H=='Avg'].set_index('task').loc[datasets,metrics])
    cmp=read(e/'evidence/ablation/compare30.csv').set_index(['task','H'])
    eq(lean[metrics],cmp.loc[lean.set_index(['task','H']).index,['pruned_'+x for x in metrics]])
    sec=read(e/'evidence/ablation/all.csv')
    assert sec.arm.nunique()==len(sec)==132
    archive=zipfile.ZipFile(e/'evidence/ablation/EvoWorld-Ablation.zip')
    frames=[]
    for stage,g in sec.groupby('stage'):
        r=read(archive.open(f'tables/{stage}_lengths.csv'))
        r=r[r.arm.isin(g.arm)].copy()
        assert set(r.arm)==set(g.arm)
        r['source']='Prune'
        frames.append(r)
    for code,path in sources.items():
        r=read(h/path)
        if 'view' in r: r=r[r['view']=='full']
        if 'split' in r: r=r[r['split'].isin(['test','full'])]
        if code=='Unified':r=r[(r.H!='Avg')&(r.arm!='Lean')]
        r=r.copy().rename(columns={'count':'origins','N':'origins','windows':'origins'})
        r['source']=code
        frames.append(r)
    cols=['source','arm','task','H','origins']+metrics
    allh=pd.concat([x[cols] for x in frames],ignore_index=True)
    allh[['H','origins']]=allh[['H','origins']].astype(int)
    assert not allh.duplicated(['source','arm','task','H']).any()
    assert (allh.groupby(['source','arm']).size()==30).all()
    assert len(allh.merge(lean[['task','H','origins']],on=['task','H','origins']))==len(allh)
    assert np.isfinite(allh[metrics].to_numpy()).all()
    eq(allh.MSE,allh.level12+allh.wave12,atol=1e-10)
    allt=aggregate(allh); alls=macro(allt)
    p=alls[alls.source=='Prune'].set_index('arm')
    eq(p.loc[sec.arm,metrics],sec[metrics])
    eq(p.loc[lean_arm,metrics],check.mean())
    for code in ['single','constrained','mse','mae']:
        d=read(e/f'evidence/records/{code}_lengths.csv')
        a=d.arm.iloc[0]; q=allh[(allh.source=='Prune') & (allh.arm==a)]
        eq(d[metrics],q.set_index(['task','H']).loc[d.set_index(['task','H']).index,metrics])
    rs=read(e/'reports/record_check.csv').drop_duplicates('arm')
    eq(rs[metrics],p.loc[rs.arm,metrics])
    assert rs.arm.iloc[0]==lean_arm
    base=sec.loc[sec.arm=='both_base',metrics].iloc[0]
    guarded=sec[(sec[metrics]<=base+1e-12).all(axis=1)]
    single=guarded[guarded.policy=='single']
    stable=single[(single.max_task_pct<=.25)&(single.max_horizon_pct<=.50)]
    assert rs.arm.tolist()==[v.nsmallest(1,m).arm.iloc[0] for v,m in [(stable,'MSE'),(single,'MSE'),(guarded,'MSE'),(sec,'MSE'),(sec,'MAE')]]
    better=(p.MSE<p.loc[lean_arm,'MSE'])&(p.MAE<p.loc[lean_arm,'MAE'])
    assert better.sum()==50
    names=['Lean','单策略均值优先','双策略四项不退','删减库最低 MSE','删减库最低 MAE']
    featured=list(zip(names,['Prune']*5,rs.arm.tolist()))+[('原双策略','Prune','both_base'),('Dual','Lag1','Dual'),('Soft','Lag2','Soft'),('Profile','Lag2','Profile'),('Whole','Lag2','Whole'),('SquareQ','Lag2','SquareQ'),('RobustPlus','Lag2','RobustPlus'),('Unified 验证选定','Unified','adaptive'),('Unified 分门','Unified','split')]
    featured.extend([('Robust','Lag2','Robust'),('BplusQ','Soft','BplusQ'),('Guard1','MAE9','Guard1'),('Trust','Trust9','Trust'),('去固定候选','Prune','single_withoutFixed_noNear')])
    parts=[];starts=[]
    for label,src,arm in featured:
        z=allt[(allt.source==src)&(allt.arm==arm)].set_index('task').loc[datasets].reset_index()
        assert len(z)==9
        for n in [7,9]:
            z.loc[len(z)]=[('七组等权' if n==7 else '九组等权'),src,arm,*z[metrics].iloc[:n].mean()]
        z.insert(0,'version',label);parts.append(z)
        b=allh[(allh.source==src)&(allh.arm==arm)].copy();b.insert(0,'version',label);starts.append(b)
    full=pd.concat(parts,ignore_index=True); fullh=pd.concat(starts,ignore_index=True)
    save(full,data/'版本对照.csv'); save(fullh,data/'版本逐长度.csv')
    v=full[full.task=='九组等权'].copy()
    for k in metrics[:2]:v['delta_'+k]=v[k]-v.loc[v.version=='Lean',k].iloc[0]
    save(v,data/'九任务版本汇总.csv')
    for k in metrics[:2]:alls['delta_'+k]=alls[k]-p.loc[lean_arm,k]
    alls['both_lower']=(alls.delta_MSE<0)&(alls.delta_MAE<0)
    alls['prune_stage']=alls.arm.map(sec.set_index('arm').stage).where(alls.source=='Prune','')
    save(alls.sort_values('MSE'),data/'历史配置总览.csv')
    save(alls[(alls.source=='Prune')&alls.both_lower].sort_values('MSE'),data/'优于Lean的50组配置.csv')
    records=[]
    for scope in ['全部同起点记录','Prune']:
        for t in ['九组等权']+datasets:
            df=alls if t=='九组等权' else allt[allt.task==t]
            if scope=='Prune':df=df[df.source=='Prune']
            for k in metrics[:2]:
                best=df.nsmallest(1,k).iloc[0]
                base_row=check.mean() if t=='九组等权' else check.loc[t]
                records.append([scope,t,k,best.source,best.arm,*best[metrics],*(best[metrics[:2]]-base_row[metrics[:2]])])
    records=pd.DataFrame(records,columns=['scope','task','lowest','source','arm']+metrics+['delta_MSE','delta_MAE'])
    save(records,data/'历史单项最低记录.csv')
    winners=[]
    for t in ['九组等权']+datasets:
        df=alls if t=='九组等权' else allt[allt.task==t]
        refrow=check.mean() if t=='九组等权' else check.loc[t]
        lower=df[(df.MSE<refrow.MSE)&(df.MAE<refrow.MAE)]
        for k in metrics[:2]:
            if len(lower):
                w=lower.nsmallest(1,k).iloc[0]
                winners.append([t,k,w.source,w.arm,w.MSE,w.MAE,refrow.MSE,refrow.MAE,len(lower)])
    save(pd.DataFrame(winners,columns=['task','lowest_among_both_lower','source','arm','MSE','MAE','Lean_MSE','Lean_MAE','n_both_lower']),data/'两项均优于Lean的单项记录.csv')
    traffic=fullh[fullh.task=='Traffic'].copy()
    save(traffic,data/'Traffic逐长度.csv')
    save(allt,proof/'历史各任务均值.csv')
    allh.to_csv(proof/'历史逐长度.csv.zip',index=False,encoding='utf-8-sig',compression={'method':'zip','archive_name':'历史逐长度.csv'})
    save(pd.DataFrame([{'source':k,'records':len(g),'path':('EvoWorld-history/'+sources[k]) if k!='Prune' else 'EvoWorld-20261224/evidence/ablation/EvoWorld-Ablation.zip#tables/*_lengths.csv'} for k,g in alls.groupby('source')]),proof/'历史来源索引.csv')
    print(len(alls),len(allh),len(allt),len(stable))
    print(v[['version']+metrics].to_string(index=False))
    print(records.iloc[:20].tail(6).to_string(index=False))
    dyn=h/'说明/正式报告配图'
    r=read(dyn/'current_vpt.csv');rr=read(dyn/'r2_vpt.csv')
    assert r[['dataset','cohort']].equals(rr[['dataset','cohort']]) and len(r)==8
    eq(r.iloc[:,2:],rr.iloc[:,2:])
    err=read(dyn/'dynamics.csv')
    for it in err.itertuples():
        eq(r[(r.dataset==it.dataset)&(r.cohort==it.period)][it.arm],it.VPT)
    r['system']=r.dataset.map({'Lorenz':'Lorenz-63','Rossler':'Rössler'})
    r['group']=r.cohort.map({'main':'主测试','fresh':'补充一','third':'补充二','independent':'独立新起点'})
    r=r[['system','group','direct','main','field','field_direct']].copy()
    for system,g in r.groupby('system',sort=False):
        assert len(g)==4
        r.loc[len(r)]=[system,'四组等权',*g.iloc[:,2:6].mean()]
    r['main_minus_direct']=r.main-r.direct;r['field_minus_main']=r.field-r.main
    assert (r.main_minus_direct>0).all() and (r.field_minus_main>0).all()
    save(r,data/'动力系统VPT.csv');save(err,data/'动力系统三组误差.csv')
    if history_only:return
    old=read(inputs/'原横向逐长度.csv')
    orig=old[old.H!='Avg.'].copy()
    orig['H']=orig['H'].astype(int)
    assert len(orig)==30
    aligned=orig.copy()
    for i,t in enumerate(datasets):
        for k in metrics[:2]:
            aligned.loc[aligned.dataset==t,'EvoWorld_'+k]=lean[lean.task==t].set_index('H').loc[aligned.loc[aligned.dataset==t,'H'],k].to_numpy()
    resc=[]; training=[]; wins_by_origin=[]
    for t in datasets[-2:]:
        jj=json.loads((inputs/(t+'.json')).read_text())
        de=read(inputs/(t+'_origins.csv'))
        assert (de.origin.to_numpy()==np.arange(spec[t]['first'],spec[t]['end_test']-47)).all()
        assert jj['scaled_sha256']==spec[t]['scaled_sha256'] and jj['count']==len(de)
        eq(de[['Lean_MSE','Lean_MAE']].mean(),check.loc[t,['MSE','MAE']])
        eq(jj['archived'],orig[orig.dataset==t][['ConDyGNet_MSE','ConDyGNet_MAE']].iloc[0])
        eq(jj['archived'],jj['historical_cpu'],1e-5)
        eq(jj['ConDyGNet'],de[['ConDyGNet_MSE','ConDyGNet_MAE']].mean())
        wm=de.Lean_MSE<de.ConDyGNet_MSE
        wa=de.Lean_MAE<de.ConDyGNet_MAE
        wins_by_origin.append([t,len(de),wm.sum(),wa.sum(),(wm&wa).sum(),(wm&wa).mean()])
        for m in metrics[:2]:
            aligned.loc[aligned.dataset==t,'ConDyGNet_'+m]=de['ConDyGNet_'+m].mean()
        log=(inputs/(t+'_train.log')).read_text()
        items=re.findall(r'Epoch: (\d+), Steps: (\d+) [|] Train Loss: ([.\d]+) Vali Loss: ([.\d]+) Test Loss: ([.\d]+)',log)
        assert len(items)==10
        bestval=min(float(y[3]) for y in items)
        for rec in items:training.append([t,int(rec[0]),int(rec[1]),*map(float,rec[2:]),int(float(rec[3])==bestval)])
        for key,desc,step in [('archived','ConDyGNet 原日志',12),('historical_cpu','ConDyGNet 原协议复算',12),('Lean_stride12','Lean 取同一子集',12),('ConDyGNet','ConDyGNet 对齐复评',1),('Lean','Lean 封存逐窗',1)]:
            resc.append([t,desc,step,jj['count'] if step==1 else jj['old_count'],jj['first'],jj['last'] if step==1 else jj['first']+(jj['old_count']-1)*12,*jj[key]])
        print(t,'old/new/lean',jj['archived'],jj['ConDyGNet'],jj['Lean'],'lower',1-np.array(jj['Lean'])/jj['ConDyGNet'])
    save(pd.DataFrame(training,columns=['task','epoch','steps','train_loss','val_loss','test_loss','min_val']),data/'PEMS训练日志摘录.csv')
    save(pd.DataFrame(wins_by_origin,columns=['task','origins','Lean_lower_MSE','Lean_lower_MAE','Lean_lower_both','both_fraction']),data/'PEMS逐起点比较.csv')
    save(pd.DataFrame(resc,columns=['task','run','stride','origins','first','last','MSE','MAE']),data/'PEMS评测对照.csv')
    def expand(z):
        rows=[];averages=[]
        for t in datasets:
            group=z[z.dataset==t]
            a=group.iloc[:,2:].mean()
            rec={'dataset':t,'H':'Avg.',**a.to_dict()}
            rows+=group.to_dict('records')+[rec];averages.append(a)
        for i,k in [(7,'七组等权'),(9,'九组等权')]:
            rows.append({'dataset':k,'H':'Avg.',**pd.DataFrame(averages[:i]).mean().to_dict()})
        return pd.DataFrame(rows)
    allrows=expand(aligned)
    origlog=aligned.copy()
    origlog[['ConDyGNet_MSE','ConDyGNet_MAE']]=orig[['ConDyGNet_MSE','ConDyGNet_MAE']]
    save(expand(origlog),data/'横向逐长度_保留ConDyGNet原日志.csv')
    save(allrows,data/'横向逐长度.csv')
    eq(allrows.iloc[-1][['EvoWorld_MSE','EvoWorld_MAE']],p.loc[lean_arm,metrics[:2]])
    rows=[]
    for _,r in allrows[allrows.H=='Avg.'].iterrows():
        for m in metrics[:2]:
            rows.append({'dataset':r.dataset,'metric':m,**{name:r[name+'_'+m] for name in models}})
    save(pd.DataFrame(rows),out/'EvoWorld横向比较结果数据.csv')
    print(allrows.tail(6).iloc[:,:6].to_string(index=False))
    for col in metrics[:2]:
        d=aligned['EvoWorld_'+col]<aligned['ConDyGNet_'+col]
        print(col,d.sum(),aligned.loc[~d,['dataset','H']].values.tolist())
    print('aligned wins',((aligned.EvoWorld_MSE<aligned.ConDyGNet_MSE)&(aligned.EvoWorld_MAE<aligned.ConDyGNet_MAE)).sum())
    print('Old ConDyGNet',expand(origlog).iloc[-1,4:6].to_list())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for flag in ['root','inputs','out']:ap.add_argument('--'+flag,type=Path,required=True)
    ap.add_argument('--local',action='store_true')
    ap.add_argument('--history-only',action='store_true')
    main(**vars(ap.parse_args()))
