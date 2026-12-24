from compare import *
from html import escape
import math
navy='#122f43';teal='#006e65';blue='#2452bb';muted='#476477';gold='#974510';rule='#d1e0e6'
fig=P/'figures'
def label(x,y,v,size=20,color=navy,w=400,align='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{align}">{escape(str(v))}</text>'
def box(x,y,w,h,fill='white',border=rule,r=12):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{border}" stroke-width="1.5"/>'
def line(points,col=rule,width=2):
    return f'<polyline points="{points}" stroke="{col}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="{width}"/>'
def svg(name,h,title,s,w=1500):
    out=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" font-family="Arial,Microsoft YaHei,sans-serif"><title>{title}</title><rect width="100%" height="100%" fill="white"/>'+s+'</svg>'
    (fig/(name+'.svg')).write_text(out,encoding='utf-8')
    return out
def tip(x,y,col):
    return line(f'{x-11},{y-7} {x},{y} {x-11},{y+7}',col,3)
def trace(v,x,y,w,h,col):
    v=np.array(v)
    z=(v-v.min())/(np.ptp(v)+1e-9)
    return line(' '.join(f'{x+i*w/(len(v)-1):.2f},{y+h*(1-r):.1f}' for i,r in enumerate(z)),col,3.2)
def architecture():
    s=label(48,53,'EVOWORLD LEAN     /     MODEL OVERVIEW',18,teal,700)
    s+=label(48,114,'先推演未来，再按已知误差分别修正水平与波形',38,navy,700)
    for x,m,v in [(1094,'MSE','0.246611'),(1290,'MAE','0.283814')]:
        s+=label(x,62,m,18,muted,600)+label(x,111,v,36,navy,700)
    s+=line('48,150 1452,150')
    s+=label(45,308,'真实观测',26,navy,700)+label(45,348,'截至 t − 1',22,muted)+label(45,527,'逐步更新',22,muted)
    s+=trace([.4*math.sin(i*.2)+math.cos(i*.45)+.09*math.cos(i*1.5) for i in range(90)],46,384,148,92,navy)
    s+=line('205,421 238,421 238,294 274,294',muted)+tip(274,294,muted)+line('238,421 238,548 274,548',muted)+tip(274,548,muted)
    for j,(title,sub,sub2,sub3,col,bg) in enumerate([('状态推演','近期 96 步 ＋ 更早历史的递归状态','推演、融合、校准 → 一条主预测','一套选择策略，保留多组冻结权重',blue,'#eff4ff'),('历史参照','共享季节分解，生成三条轨迹','多尺度回归 · 逐变量周期 · 历史分块','分块回归压缩至秩 16',teal,'#e9f7f3')]):
        y=182+j*254
        s+=box(283,y,457,217,bg,'#c9dcdf',18)+label(310,y+46,'0'+str(j+1),21,col,700)+label(353,y+47,title,29,navy,700)+label(310,y+91,sub,22,muted)+line(f'310,{y+112} 709,{y+112}')
        s+=label(310,y+153,sub2,21,col,700)+label(310,y+190,sub3,19,muted)
        s+=line(f'741,{y+112} 799,{y+112}',col,2.5)+tip(799,y+112,col)
    s+=box(808,182,423,471,'#f7f9fb',rule,18)+label(835,228,'03',21,gold,700)+label(878,229,'分量融合',29,navy,700)+label(835,271,'每 12 步投影到两个正交分量',22,muted)
    for idx,(name,sub,col) in enumerate([('水平','块内均值',blue),('波形','去均值残差',teal)]):
        y=298+119*idx
        arr=np.array([math.sin(i*math.pi/12)+.18*math.cos(i*.76)+.045*i for i in range(48)])
        mean=arr.reshape(-1,12).mean(1).repeat(12)
        s+=box(833,y,374,102)+label(852,y+42,name,24,col,700)+label(852,y+78,sub,19,muted)
        s+=trace(mean if idx==0 else arr-mean,988,y+23,198,57,col)
    s+=label(835,571,'分别估计三种参照的贡献',23,navy,700)+label(835,614,'每个分量保留至少 20% 主预测',21,muted)
    s+=line('1232,421 1276,421',muted)+tip(1276,421,muted)+label(1294,309,'未来轨迹',26,navy,700)+label(1294,349,'水平 ＋ 波形',22,muted)+label(1294,527,'还原原始单位',21,muted)+trace(arr,1296,383,149,92,navy)
    s+=box(45,685,1410,68,'#ebf1f4','#ebf1f4')+label(76,728,'到期反馈',23,navy,700)+label(219,728,'完整预测到期后更新选择统计。抽样块到期后更新分量权重。只用已观测的真值，不回填预测。',21,muted)
    s+=label(47,795,'九个数据集等权平均。曲线为结构示意，实际预测样例见报告。',18,muted)+label(1452,795,'EvoWorld Lean    /    01',18,muted,600,'end')
    return svg('architecture',822,'EvoWorld Lean 架构',s)

def grid():
    s=label(43,54,'EVOWORLD   /   LEAN     +     FORECAST BENCHMARK',17,teal,700)+label(43,107,'逐步长对照  ·  MSE / MAE',38,navy,700)
    s+=label(1455,70,'13 / 30',38,teal,700,'end')+label(1455,106,'同时低于所列论文的两项最低值',20,muted,500,'end')
    s+=line('45,138 1455,138')+label(43,186,'数据集',22,muted,700)
    for j,h in enumerate(['48','96','192','336','720','任务均值']):
        s+=label(299+j*208,186,h,23,navy,700,'middle')
    for i,n in enumerate(tasks):
        y=208+85*i
        s+=label(44,y+45,n,21,navy,700)
        for j,h in enumerate(['48','96','192','336','720','Avg']):
            x=198+j*208
            if (n,h) not in A:
                s+=box(x,y,200,78,'#f7f9fa','#f7f9fa',8)+label(x+100,y+47,'—',22,muted,400,'middle')
                continue
            score=A[n,h];q=win(n,h,'Envelope')
            bg,fg,caption={'both':('#d8f1ea',teal,'双胜'),'MSE':('#e8effc',blue,'仅 MSE'),'MAE':('#e8effc',blue,'仅 MAE'),'neither':('#fff0e3',gold,'均未胜')}[q]
            s+=box(x,y,200,78,bg,bg,8)+label(x+100,y+32,'%.4f / %.4f'%tuple(score[:2]),20,navy,700,'middle')+label(x+100,y+62,caption,18,fg,700,'middle')
    s+=label(45,1011,'表内是本模型误差。双胜按未舍入分数判定，参照可来自两篇论文。横线表示没有该长度的实验。',21,muted)
    s+=label(45,1051,'各论文的输入、起点和反馈条件不同。任务均值以论文公布的均值比较，PEMS 只比较 48 步。',21,muted)
    return svg('scorecard',1085,'逐步长比较',s)

def example():
    f=read('example.csv')
    vals=[np.array([float(r[k]) for r in f]) for k in ['truth','prediction']]
    s=label(42,43,'ETTh1  /  最后一列  /  起点 11640  /  预测 336 步',20,muted,700)
    for j,(cap,col) in enumerate([('真实值',navy),('模型预测',teal)]):
        x=915+j*220
        s+=line(f'{x},35 {x+53},35',col,4)+label(x+66,44,cap,21,col,700)
    for i,(title,data) in enumerate([('完整轨迹',vals),('12 步水平',[z.reshape(-1,12).mean(1).repeat(12) for z in vals]),('块内波形',[z-z.reshape(-1,12).mean(1).repeat(12) for z in vals])]):
        v=90+i*168
        lo=min(x.min() for x in data);hi=max(x.max() for x in data)
        s+=label(41,v+74,title,23,navy,700)
        for j in range(3):
            a=v+j*62
            s+=line(f'246,{a} 1440,{a}',rule,1)+label(225,a+7,'%.2f'%(hi-j*(hi-lo)/2),18,muted,400,'end')
        for arr,col in zip(data,[navy,teal]):
            s+=line(' '.join(f'{246+1194*k/335:.1f},{v+124*(hi-z)/(hi-lo):.1f}' for k,z in enumerate(arr)),col,2.6)
    for j in [1,48,96,144,192,240,288,336]:
        s+=label(246+1194*(j-1)/335,592,j,19,muted,400,'middle')
    s+=label(47,597,'预测步',19,muted,500)
    return svg('trajectory',625,'固定起点真实预测',s)
if __name__=='__main__':
    for func in [architecture,grid,example]:func()

