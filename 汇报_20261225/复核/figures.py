"""Recreate the tables and VPT figure from the accompanying CSVs.
python figures.py --out path/to/EvoWorld
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.patches import Rectangle
mpl.rcParams.update({'svg.fonttype':'path','svg.hashsalt':'ew-1225','pdf.fonttype':42})
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
out=args.out
def font(bold=False,latin=False):
    fn='Bold' if bold else 'Regular'
    if latin:
        return fm.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')
    for p in [Path.home()/f'Library/Fonts/NotoSansCJKsc-{fn}.otf',Path(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{fn}.ttc'),Path('/System/Library/Fonts/STHeiti '+('Medium' if bold else 'Light')+'.ttc')]:
        if p.exists():return fm.FontProperties(fname=str(p))
    return fm.FontProperties(family=['Noto Sans CJK SC','SimHei','sans-serif'],weight='bold' if bold else 'normal')
fonts={(k,l):font(k,l) for k in (0,1) for l in (0,1)}
ink='#142D44'; quiet='#4D6377'; teal='#00766D'; blue='#195799'; gold='#B6531D'; red='#B22938'; grid='#CEDAE1'; pale='#E7F4F0'; soft='#F2F6F9'; white='#FFFFFF'
def setup(width,height):
    global W,H,fig,ax
    W,H=width,height
    fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(H,0);ax.set_axis_off()
def rect(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,fc=c,lw=0,zorder=0))
def line(x1,y1,x2,y2,c=grid,lw=1,z=1):
    ax.plot([x1,x2],[y1,y2],c=c,lw=lw,solid_capstyle='butt',zorder=z)
def txt(x,y,s,size=18,col=ink,b=False,a='left',latin=None):
    if latin is None:latin=all(ord(i)<256 for i in str(s))
    ax.text(x,y,s,fontsize=size*.72,fontproperties=fonts[b,latin],color=col,ha=a,va='center',zorder=5)
def finish(fname):
    for ext in ['svg','png']:
        fig.savefig(out/(fname+'.'+ext),dpi=200,metadata={'Creator':'EvoWorld','Date':None} if ext=='svg' else {'Software':'EvoWorld'},facecolor='white')
    plt.close(fig)
def heading(title,marker,subtitle):
    txt(44,33,'EVOWORLD     /     '+marker,15,teal,True)
    txt(W-44,33,'2026.12.25',15,quiet,True,'right')
    line(44,54,W-44,54,ink,1.3)
    txt(44,93,title,35,ink,True)
    txt(44,137,subtitle,19,quiet)
def dynamics():
    df=pd.read_csv(out/'数据/动力系统VPT.csv')
    setup(1660,1020)
    heading('闭环推演延长有效预测时间，仅用三维动力学核表现最好','DYNAMICS   /   VPT','Lorenz-63 与 Rössler 的 8 组初值结论一致。读取 60 步，向前预测 300 步，VPT 越大表示轨迹跟随越久。')
    txt(44,196,'动力系统',18,quiet,True)
    txt(216,196,'初值组',18,quiet,True)
    x0=372;xe=996
    pos=lambda v:x0+(xe-x0)*v/10.
    txt((x0+xe)/2,176,'有效预测时间（Lyapunov 时间）',16,quiet,False,'center')
    for j in range(0,11,2):
        x=pos(j);txt(x,206,str(j),16,quiet,False,'center');line(x,224,x,863,grid,.6)
    cols=[1104,1242,1386,1540]
    keys=['direct','main','field','field_direct']
    for x,lab,color in zip(cols,['一次性','完整闭环','仅三维核','三维核一次性'],[quiet,teal,gold,quiet]):
        txt(x,196,lab,18,color,True,'center')
    line(44,224,W-44,224,ink,1.2)
    for j,(sys,d) in enumerate(df.groupby('system',sort=False)):
        top=224+j*320
        txt(44,top+34,sys,23,ink,True)
        txt(44,top+66,'四组均值差',15,quiet)
        txt(44,top+94,f"+{d.iloc[-1].main_minus_direct:.4f}",22,teal,True)
        txt(44,top+122,'闭环减一次性',14,quiet)
        for i,(_,r) in enumerate(d.iterrows()):
            av=i==4
            y=top+i*64+32
            if av:rect(196,y-32,W-240,64,pale)
            if i!=4:line(196,y+32,W-44,y+32,grid,.55)
            txt(216,y,r['group'],18,ink,av)
            for k,offset,clr in [('main',-7,teal),('field',7,gold)]:
                x=pos(r[k])
                line(x0,y+offset,x,y+offset,clr,4.8 if av else 3.6,2)
                ax.scatter([x],[y+offset],marker='o' if k=='main' else 's',s=48 if av else 36,c=[clr],zorder=3)
            x=pos(r.direct);line(x,y-15,x,y+15,ink,2.4,4)
            for k,z,clr in zip(keys,cols,[quiet,teal,gold,quiet]):
                txt(z,y,f'{r[k]:.4f}',20,clr,av or k in ('main','field'),'center')
        line(44,top+320,W-44,top+320,ink,1.15)
    txt(44,894,'图中深色竖线表示一次性预测，绿色圆点表示完整闭环，橙色方点表示仅三维核。最右列列出三维核直接输出整段轨迹的结果。',17,quiet)
    txt(44,930,'每组 3 个种子，每个种子 20 个起点。取三坐标平均 sMAPE 首次超过 30% 前的有效步数，先取起点中位数并除以 30，再平均三个种子。',17,quiet)
    txt(44,973,'来源为 EvoWorld 历史动力学专用分支的 current_vpt.csv 与 r2_vpt.csv。此项独立计分，未计入九任务均值。',16,quiet)
    finish('EvoWorld动力系统结果图')
def paper():
    a=pd.read_csv(out/'数据/横向逐长度.csv',float_precision='round_trip')
    a=a[~(a.dataset.isin(['PEMS03','PEMS08']) & a.H.eq('Avg.'))]
    models=['EvoWorld','ConDyGNet','TimeFilter','DUET','SOFTS','Leddam','iTransformer','PatchTST','DLinear']
    l=44;x0=277;cw=108;right=x0+18*cw;hh=42;top=254;btm=top+len(a)*hh
    setup(right+44,btm+160)
    heading('九个数据集的多步预测误差','FORECASTING   /   30 SETTINGS','EvoWorld 采用同一套 Lean 配置。每个数据集内按预测长度等权，再按数据集等权。PEMS03 和 PEMS08 只测 48 步。')
    txt(right-327,101,'最小值',18,red,True)
    txt(right-216,101,'次小值',18,blue,True)
    line(right-216,117,right-161,117,blue,1.3)
    txt(right,101,'误差越低越好',17,quiet,False,'right')
    rect(l,170,right-l,84,soft)
    txt(l+14,211,'数据集',20,ink,True);txt(x0-52,212,'步数',19,ink,True,'center')
    for i,model in enumerate(models):
        x=x0+2*i*cw
        if i==0:rect(x,170,2*cw,84,pale)
        txt(x+cw,193,'EvoWorld Lean' if i==0 else model,21,teal if not i else ink,True,'center')
        line(x+9,213,x+2*cw-9,213,grid,.8)
        for b,m in enumerate(['MSE','MAE']):txt(x+(b+.5)*cw,233,m,17,quiet,True,'center')
        line(x,170,x,btm,grid,.75)
    line(l,170,right,170,ink,1.25);line(l,top,right,top,ink,1.25)
    prev=None
    for n,(_,r) in enumerate(a.iterrows()):
        y=top+(n+.5)*hh; ds=r.dataset; summary='等权' in ds
        av=r.H=='Avg.' or ds.startswith('PEMS')
        if av:rect(l,y-hh/2,right-l,hh,pale if summary else soft)
        if prev!=ds or summary:
            line(l,y-hh/2,right,y-hh/2,ink if summary else '#91A8B8',1.15 if summary else .75)
            txt(l+12,y,ds,19,teal if summary else ink,True)
        prev=ds
        txt(x0-52,y,'' if summary else ('均值' if av and not ds.startswith('PEMS') else r.H),17,ink if av else quiet,av,'center')
        for z,k in enumerate(['MSE','MAE']):
            vals=[r[m+'_'+k] for m in models]
            ranks=sorted(set(vals))
            for i,v in enumerate(vals):
                rank=ranks.index(v); x=x0+(2*i+z+.5)*cw
                txt(x,y,f'{v:.4f}',18,red if rank==0 else blue if rank==1 else ink,rank==0 or summary,'center')
                if rank==1:line(x-32,y+13,x+32,y+13,blue,1.0)
    line(l,btm,right,btm,ink,1.4)
    txt(l,btm+32,'ConDyGNet 的两项 PEMS 结果为本地适配权重的全起点复评。两模型均按训练段尺度评分，PEMS03 共 5,099 个起点，PEMS08 共 3,429 个起点。',19,quiet)
    txt(l,btm+71,'首七组使用 96、192、336、720 步。其余基线沿用原横向表，输入历史、预处理和训练预算可能不同。排名按表内未舍入值计算，仅表示表内数值次序。',19,quiet)
    txt(l,btm+111,'原适配测试每 12 步抽样，PEMS03 为 0.112963 / 0.220675，PEMS08 为 0.132160 / 0.224122。两组原日志单独保留，不与本表复评值混算。',18,quiet)
    finish('EvoWorld结果对比总表')
def versions():
    d=pd.read_csv(out/'数据/版本对照.csv',float_precision='round_trip')
    names=list(d.version.unique())[:5]+['Profile']
    labels=['Lean','单策略均值优先','双策略四项不退','最低 MSE','删减库最低 MAE','Profile']
    tasks=d.task.unique()
    setup(1980,992)
    heading('六套配置在九个数据集上的表现','MODEL RECORDS   /   6 CONFIGURATIONS','每列使用同一配置跨数据集汇总，MSE 和 MAE 成对展示。绿色标出本表六列中各行的最低误差，按未舍入值判断。')
    top=262;hd=51;l=44;right=W-l;cw=(right-220)/12
    rect(44,178,right-l,84,soft);txt(58,220,'数据集',20,ink,True)
    for k,name in enumerate(labels):
        x=220+2*k*cw;txt(x+cw,201,name,21,ink,True,'center')
        for z,m in enumerate(['MSE','MAE']):txt(x+cw*(z+.5),240,m,17,quiet,True,'center')
        line(x,178,x,top+len(tasks)*hd,grid,.85)
        line(x+9,221,x+2*cw-9,221,grid,.65)
    line(l,178,right,178,ink,1.2)
    for j,t in enumerate(tasks):
        y=top+(j+.5)*hd
        if j>=9:rect(l,y-hd/2,right-l,hd,pale)
        if j in [6,8]:rect(l,y-hd/2,right-l,hd,soft)
        line(l,y-hd/2,right,y-hd/2,ink if j in [0,9] else grid,1 if j in [0,9] else .55)
        txt(l+14,y,t,19,ink,True)
        z=d[d.task==t].set_index('version').loc[names]
        for m,metric in enumerate(['MSE','MAE']):
            for i,value in enumerate(z[metric]):
                win=value==z[metric].min()
                txt(220+cw*(i*2+m+.5),y,f'{value:.6f}',19,teal if win else ink,win or j>=9,'center')
    b=top+hd*len(tasks);line(l,b,right,b,ink,1.15)
    txt(l,b+36,'最低 MSE 来自 132 项删减实验中的双策略配置。其波形误差略增。四项不退版要求 MSE、MAE、水平误差、波形误差的九任务均值均不高于原双策略。',18,quiet)
    txt(l,b+76,'Profile 来自更早的第二轮历史参照实验，九任务 MAE 低于删减库最低 MAE，MSE 则高于 Lean。所有版本均为旧测试段记录。',18,quiet)
    txt(l,b+117,'七组等权包含前七个数据集，九组等权再加入 PEMS03 与 PEMS08。单任务最低值没有拼接成另一套模型。',17,quiet)
    finish('EvoWorld历史版本对照')
if __name__=='__main__':
    dynamics();paper();versions()
