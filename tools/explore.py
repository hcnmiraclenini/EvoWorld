"""Create a portable comparison table. It has no CDN or data-file dependency."""
from compare import *
import html
from collections import defaultdict
def versions():
    out={'精简版 Lean': A}
    for name,tag in [('单策略 · 均值优先','single'),('高精度存档 · 四项不退','constrained'),('最低 MSE 存档','mse'),('最低 MAE 记录','mae')]:
        data={key(r):np.array([float(r[m]) for m in metrics]) for r in read('records/'+tag+'_lengths.csv')}
        assert set(data)=={k for k in A if k[1]!='Avg'}
        for r in read('records/'+tag+'_tasks.csv'):
            data[r['task'],'Avg']=np.array([float(r[m]) for m in metrics])
            np.testing.assert_allclose(data[r['task'],'Avg'],np.mean([data[r['task'],str(h)] for h in spec[r['task']]['horizons']],0),atol=1.e-10,rtol=0)
        out[name]=data
    return out
def render():
    V=versions()
    rows=[]
    urls={key(r)+(r['method'],):r['url'] for r in pub}
    for n in tasks:
        for h in ['Avg']+list(map(str,spec[n]['horizons'])):
            others={}
            for m in ['Envelope','TStruct','CARNet','MS-FLOW']+series+local:
                if (n,h,m) not in B:continue
                src=types[n,h,m]
                url=urls.get((n,h,m),urls.get((n,'48',m),''))
                others[m]=[*B[n,h,m],src,url]
            rows.append([n,h,{v:list(V[v][n,h]) for v in V},others])
    comparelist=['Envelope','TStruct','CARNet','MS-FLOW']+[m for m in series if m not in ('TStruct','CARNet','MS-FLOW')]+local
    def options(values):
        return ''.join('<option value="'+html.escape(x)+'">'+html.escape('各论文逐项最低线' if x=='Envelope' else x)+'</option>' for x in values)
    out="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvoWorld · 逐长度对照</title>
<style>
body{font:15px/1.6 "Microsoft YaHei",sans-serif;color:#16364b;background:#f3f7f9;margin:0}
main{max-width:1260px;margin:auto;padding:3vw}a{color:#036ba3;text-underline-offset:4px}
nav{font-size:14px}nav a{margin-right:22px}h1{font-size:30px;margin:15px 0 4px}
p{margin:5px 0 18px;color:#455f75}.choose{display:flex;flex-wrap:wrap;gap:14px}
select{color:#14374d;background:white;font-size:15px;padding:8px 14px;display:block;border:1px solid #acc5d5;border-radius:5px}
label{color:#305774;font-size:13px}#summary{margin:20px 0 9px;display:flex;flex-wrap:wrap;gap:14px}
#summary div{background:white;min-width:150px;flex:1;padding:12px 20px;border-top:3px solid teal}
strong{display:block;font-size:24px;font-variant-numeric:tabular-nums}
article{overflow:auto;max-height:68vh;background:white}table{width:100%;border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;font-size:14px}
td,th{border-bottom:1px solid #dae5eb;white-space:nowrap;padding:8px;text-align:right}td:first-child,th:first-child,td:last-child,th:last-child{text-align:left}
th{position:sticky;top:0;background:#123147;color:white}td:last-child{font-size:12px;max-width:220px;white-space:normal}
.avg{font-weight:700;background:#e6eff5}tr:hover{background:#fff5d9}.good{color:#006451;background:#d2efe5}.bad{color:#934417;background:#fef1e5}.both{color:#006451;font-weight:bold}.plain{color:#596e82}
small{display:block;margin-top:12px;font-size:13px;color:#516879}
</style><main><nav><a href="report.html">架构与实证报告</a><a href="report.pdf">PDF</a><a href="comparison.csv">精简版全表</a><a href="../evidence/public.csv">论文来源</a></nav>
<h1>逐个数据集，对齐每个预测长度</h1><p>每次查看一个固定模型。负差值表示 EvoWorld 误差更低。只比较有公开读数或实跑数据的格子。</p>
<div class="choose">
<label>冻结版本<select id="version">@@V@@</select></label>
<label>参照模型<select id="method">@@M@@</select></label>
<label>数据集<select id="task">@@N@@</select></label>
<label>预测长度<select id="lead">@@H@@</select></label>
<label>双胜判据<select id="tol"><option value="0">两项严格低于</option><option value="0.0005">两项均领先超过 0.0005</option></select></label>
</div><div id="summary" aria-live="polite"></div><p id="scope"></p>
<article><table><thead><tr><th>数据集</th><th>步长</th><th>本版 MSE</th><th>参照 MSE</th><th>差值 %</th><th>本版 MAE</th><th>参照 MAE</th><th>差值 %</th><th>判定</th><th>水平</th><th>波形</th><th>来源</th></tr></thead><tbody id="out"></tbody></table></article>
<small>每任务均值先对该任务的预测长度等权汇总，PEMS 只有 48 步。任务双胜与逐长度双胜分别统计，绝不重复计数。矩阵缺失以横线表示。参照最低线依次列出 MSE 与 MAE 的来源，可能跨论文。论文读数保留原始精度。判定使用计算前的完整小数。</small>
<small>水平与波形按每 12 步分解 MSE。四版均为既往测试区间的结果。更换选项只用于查看历史成绩，不会在模型内部按数据集选择配置。最低 MAE 版本仅保存成绩。</small></main>
<script>
const data=@@DATA@@;
const el=id=>document.getElementById(id);
function draw(){
 const v=el('version').value,m=el('method').value,n=el('task').value,h=el('lead').value,tol=Number(el('tol').value);
 let cols=[0,0,0,0],s=[],tab='';
 const fmt=x=>x.toFixed(6);
 for(const [name,lead,obs,base] of data){
  const avg=lead==='Avg';
  if((n!=='全部'&&n!==name)||(h==='均值'&&!avg)||(h!=='全部'&&h!=='均值'&&h!==lead))continue;
  const x=obs[v], b=base[m];
  if(avg)s.push(x);
  let cells='',result='—',source='—';
  if(b){
   const good=[0,1].map(k=>b[k]-x[k]>tol);
   const idx=avg?0:2;cols[idx+1]++; if(good[0]&&good[1])cols[idx]++;
   result=good[0]&&good[1]?'<span class="both">双胜</span>':good[0]?'仅 MSE':good[1]?'仅 MAE':'均未胜';
   source=m==='Envelope'?b[2].replace('/', ' / '):b[3]?'<a href="'+b[3]+'" target="_blank" rel="noopener">论文原表 ↗</a>':'同起点实跑';
   for(const k of [0,1]){
    const d=(x[k]/b[k]-1)*100;
    cells+='<td>'+fmt(x[k])+'</td><td>'+b[k].toFixed(b[2]==='same_origins'?6:3)+'</td><td class="'+(good[k]?'good':d>0?'bad':'plain')+'">'+(d>0?'+':'')+d.toFixed(3)+'</td>';
   }
  }else for(const k of [0,1])cells+='<td>'+fmt(x[k])+'</td><td>—</td><td>—</td>';
  tab+='<tr class="'+(avg?'avg':'')+'"><td>'+name+'</td><td>'+(avg?'均值':lead)+'</td>'+cells+'<td>'+result+'</td><td>'+fmt(x[2])+'</td><td>'+fmt(x[3])+'</td><td>'+source+'</td></tr>';
 }
 el('out').innerHTML=tab||'<tr><td colspan="12">该任务没有这个预测长度。</td></tr>';
 const score=k=>cols[k+1]?cols[k]+' / '+cols[k+1]:'—';
 const mean=k=>s.length?fmt(s.reduce((z,x)=>z+x[k],0)/s.length):'—';
 el('summary').innerHTML=[['任务平均 MSE',mean(0)],['任务平均 MAE',mean(1)],['任务双胜',score(0)],['逐长度双胜',score(2)]].map(([a,b])=>'<div>'+a+'<strong>'+b+'</strong></div>').join('');
 el('scope').textContent=(m.includes('Linear')&&m!=='DLinear'?'两种共享线性结构均重新拟合，训练目标和测试起点对齐，历史信息量不同。':'论文与本模型的可见历史、起点和反馈规则可能不同。')+' 任务平均只在显示均值行时计算，涵盖筛选出的全部任务。';
}
for(const id of ['method','task','lead','tol','version'])el(id).addEventListener('change',draw);
draw();
</script></html>"""
    out=out.replace('@@V@@',options(list(V))).replace('@@M@@',options(comparelist)).replace('@@N@@',options(['全部']+tasks)).replace('@@H@@',options(['全部','均值','48','96','192','336','720'])).replace('@@DATA@@',json.dumps(rows,ensure_ascii=False,allow_nan=False))
    (P/'explore.html').write_text(out,encoding='utf-8')
if __name__=='__main__':render()

