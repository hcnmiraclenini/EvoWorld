from compare import *
from figures import architecture, grid, example
from html import escape
import base64
def p(txt):return '<p>'+txt+'</p>'
def h(txt):return '<h2>'+txt+'</h2>'
def note(txt):return '<aside>'+txt+'</aside>'
def math(txt):return '<div class="math">'+txt+'</div>'
def link(ref,txt):return f'<a href="{ref}">{txt}</a>'
def ar(id,page,title):return link('https://arxiv.org/pdf/'+id+'#page='+str(page),title)
def fmt(pair,nd=6):
    return ('%.*f / %.*f'%(nd,pair[0],nd,pair[1]))
def cell(x,y):return f'<b class="yes">{x:.5f}</b>' if x<y else f'{x:.5f}'
def num(x):return f'{x:.6f}'
def pct(x):return f'{x:+.3f}%'
def tag(x):
    cap={'both':'双胜','MSE':'仅 MSE','MAE':'仅 MAE','neither':'均未胜'}
    return '<span class="'+('yes' if x=='both' else 'no' if x=='neither' else 'one')+'">'+cap[x]+'</span>'
def table(head,rows,kind=''):
    return '<table class="'+kind+'"><thead><tr>'+''.join('<th>'+v+'</th>' for v in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def boxes(items):
    return '<div class="tiles">'+''.join('<div><strong>'+a+'</strong><small>'+b+'</small></div>' for a,b in items)+'</div>'
pages=[]
def page(topic,tit,sub,body):
    i=len(pages)+1
    pages.append(f'<section id="p{i}"><header>EVOWORLD　/　LEAN　 <em>{topic}</em><span>RESEARCH REPORT　 ·　 {i:02}</span></header><h1>{tit}</h1><div class="sub">{sub}</div>{body}<footer>EVOWORLD LEAN　 ·　 冻结推理版　 /　 2026.12 <span>{i:02}</span></footer></section>')
env='Envelope'
ts=ar('2610.17864',28,'TStruct 表 10')
car=ar('2607.21681',10,'CARNet 表 2')
ms=ar('2605.08289',16,'MS-FLOW 表 9')
ms2=ar('2605.08289',17,'表 11')
head=architecture()
page('研究结论','历史何时值得信任？','EvoWorld Lean 的状态推演、长期记忆与到期反馈',
head+boxes([('0.246611','平均 MSE'),('0.283814','平均 MAE'),('−47.76%','权重体积'),('376 / 376','重构前后预测哈希一致')])+
h('结论先按证据强度分三层')+
p('<b>同起点实跑。</b>固定本模型，在九个数据集重拟合公开的 Linear 与 NLinear 结构，各用 96、720 步历史。按数据集平均，两项误差都低于四组对照。逐长度看，最强的 720 步 NLinear 在 ETTh2 三个长度上仍有更低 MSE。')+
p('<b>论文数值。</b>对 '+car+'，按任务双胜 8/9。对 '+ms+'、'+ms2+' 为 7/9。对 '+ts+' 为 3/7。把所列来源逐指标取低值，双胜 4/9，逐长度 13/30。不同论文的历史长度和反馈条件有别。')+
note('建议以精简版作为研究主线。可主张的贡献是把到期反馈约束写进水平与波形的独立读出。现有证据不足以宣称最新 SOTA 双胜 8/9。'))

page('研究问题','旧历史可以看对节奏，却看错水平','预测目标是未来轨迹。模型需要决定哪些历史信息仍然适合当前时段。',
p('例如，工作日用电仍在午后见峰，但本周总负荷已经下降。直接复制旧曲线会抬高均值，完全舍弃历史又会丢掉峰谷时间。我们让同一条历史轨迹对均值和波动分别投票。')+
example()+
p('图为 ETTh1 测试首起点后第 120 步、最后一列、连续 336 步的真实输出。选点规则写在 study/replay.py。纵轴均为训练段标准化单位，各图使用独立刻度。这是机制示例，单条曲线不用于证明整体优势。')+
h('从动机到可反驳的预测')+
table('研究假设|对应验证|目前证据',[
('水平与波形可信度不同','强制使用同一组融合权重','平均波形误差增加 0.0774%'),
('部分近期信息重复','删除外层额外近期队列','平均 MSE 下降 0.2032%'),
('历史分块有用但冗余','删除整条路径或压缩矩阵','删后 PEMS03 水平升 2.13%'),
('更多候选有边际成本','删除保守分支和延迟选择','与压缩组合后保住四项均值')],'left')+
note('这些方向来自已有消融。平均差异很小，且旧测试区间已被反复使用。机制是否可迁移到未见区间仍需验证。'))

page('系统定义','一条时间线，三类状态，一次读出','把整个模型写成带到期反馈的因果状态系统。以下是现有实现的统一表示。',
h('1　状态转移')+
p('设 t 是尚未看到的第一行，x 为真实观测，Iₜ 只包含 x₀ 到 xₜ₋₁ 和训练后已冻结的参数。Xₜ 是最近 96 行。系统状态由物理历史的编码、已到期的误差统计和尚未到期的预测组成。')+
math('Sₜ = (Xₜ, Mₜ, Hₜ, Gₜ, Jₜ)　　Sₜ₊₁ = Fθ(Sₜ, xₜ)　　ŷₜ = Rθ(Sₜ)　　(1)')+
table('状态|更新内容|落实位置',[
('Xₜ、Mₜ','近期观测与旧历史滤波状态。收到 xₜ 时，最旧的 xₜ₋₉₆ 写入记忆。','engine/iir.py'),
('Hₜ','用于季节拟合、日周参照和分块回归的可见历史。实际保留完整前缀。','history.py'),
('Gₜ','完整预测已到期的损失、内层门控统计和外层分量矩阵。','selector.py、feedback.py'),
('Jₜ','等待真实值到达的轨迹。预测值只用于后续对账。','engine/stream.py')],'left')+
h('2　候选生成与选择')+
math('Bₜ = Select(Gₜ, Candidatesθ(Xₜ, Mₜ, Hₜ))　　　 Dₜ,ᵢ = Rₜ,ᵢ − Bₜ　　(2)')+
p('Bₜ 是从主体及其修正轨迹中选出的一条主预测。Rₜ,ᵢ 是三种历史参照。Dₜ,ᵢ 表示这些参照希望把主预测往哪个方向改。每个变量、每段预测距离分别估计改动幅度。')+
h('3　反馈时间约束')+
math('完整轨迹可评分　s + h ≤ t　　　 抽样块可评分　s + b + 12 ≤ t　　(3)')+
p('s 为发出预测的起点，b 为从 0 开始的块偏移。外层每 12 次观测刷新一次统计，在各预测区间采首、中、尾三块。各块分别等真值揭晓。比如 720 步目标的首个 12 步块先到期，并不意味着整条 720 步轨迹可以结算。')+
note('这是一套状态与读出方程。实际系统保留多组网络、任务专用规则和历史缓存。只有递归滤波的维度固定，整套部署的内存并非常数。'))

page('推演与记忆','从最近观测推演，用更早历史约束偏移','以下写出主干的主要计算，省略变量与批量下标。具体实现见 engine/base/world.py。',
h('观测写入与未来轨迹')+
p('每变量编码近期变化、周期位置及跨变量关系，形成 128 维状态 z 和观测响应。不同时间尺度的系数由状态生成，谱基、慢衰减、瞬态、通道交换和振子共同给出预测。')+
math('D = ℓ + o + σ [aB + 0.22 vH + 0.38 ((p ⊙ g) E + (q ⊙ (1−g)) Δ) <br>　　　　　　+ 0.23 cX + R(z)]　　　　　　　　　　　　　　　　　(4)')+
p('ℓ、o、σ 分别表示基准水平、偏移与尺度。B 由谱极点的复幂构造。H 和 E 是两组指数时间基，Δ 表示瞬态响应，c 包含低秩通道交换。预测区间可并行计算。超过训练覆盖的部分谱基会向周期参照收缩。')+
h('每 12 步推进三组耦合相位')+
math('a′ = a + A　　b′ = b + B₀ + k tanh(1.5 sin a′)<br>c′ = c + C + r tanh(sin b′ + 0.5 cos a′)')+
p('这里的 a、b、c 为局部相位变量。R(z) 用三组相位的正弦、余弦读出零均值块内波动与跨块水平变化。三角依赖支持累积和并行求解，并不把未来真值输入状态。')+
h('长期滤波状态的因果边界')+
p('每变量、每记忆种子维护 8 个实低通、12 个复振子和 2 个基准与方差状态，共 34 个实数。发出 t 的预测时，旧分支最后见到 xₜ₋₉₇。以离开近期窗口的观测 x 为输入，令 u=x−μ。')+
math('l′ = l + α(x−l)　　 z′ = exp(−β+iω) z + (1−exp(−β)) u<br>μ′ = μ + γu　　　 V′ = V + γ(u²−V)　　 γ=1−2⁻¹ᐟ³⁸⁴')+
p('滤波特征先按近期方差与旧状态方差的合成尺度归一化。残差头输出经 0.25 tanh 限幅，再乘合成尺度与训练标准差的比值，插值到所需长度。滤波极点幅度受限，不能据此证明整个系统严格收缩。')+
note('世界模型的含义限于观测状态下的未来轨迹推演。没有验证动作干预、反事实推理或物理因果识别。'))

page('融合与决策','哪些路径还在参与预测？','单套选择策略与单张网络是两件事。以下保留真实的分支和校准依赖。',
h('先做主体增强，再选整条轨迹')+
p('记 S 为原主体校准前的轨迹，C 是任务校准，Jₛ 是第 s 个联合推演与记忆残差 eₛ 的和，δₛ 是 Jₛ 减去对应对照推演的差。依据已经固定的任务与预测段配置，使用下列接法并对三个种子求均值。')+
math('C(S+δₛ)　　 C(S+eₛ)　　 C(S[主轨迹换为 Jₛ]+δₛ/2)')+
p('固定读出还可直接选原主体。ETTh2 的前 336 步采用原读出侧，后段才加入长期滤波残差，其他历史参照仍可影响最终输出。ETTh2、ETTm2 的增强路径只需要记忆残差，免去额外对照推演。ETTh2 保留已训练的学生网络，在线无需调用教师。')+
p('在主体结果上构造直接修正、中位数、绝对误差、可信度、全局和局部校正等候选。七个任务有 7 条，ETTh2、ETTm2 增加年度直接修正后有 8 条。完整长度损失到期后才进入选择统计。每 12 步，用统一代价从中选一条。')+
math('代价 = 0.60 MAE* + 0.40 MSE* + 0.35 [(L*−1)₊ + (W*−1)₊]')+
p('星号表示相对参照归一化、按长度置信度合并的近期与累计误差。默认直接修正另减 0.0008。系数和偏置是保留的工程设置，未由理论唯一确定。')+
h('三条历史参照共享一份季节基准')+
table('信息来源|要回答的问题|实现',[
('多尺度共享回归','近期细节能否推广到多个变量？','近期、池化和日周特征共享回归'),
('逐变量周期回归','这个变量通常在何时重复？','慢水平与日、周同相位历史'),
('分块历史回归','过去数周的轮廓能否解释未来？','152 维特征，经秩 16 矩阵读出')],'left')+
note('年度拟合只用训练前缀。历史参照既可看到近期也可看更早历史。整套模型的有效输入超过 96 步，且会随真实观测更新统计。'))
page('训练与部署','模型是怎样学出来的？','权重分阶段学习。部署后保持冻结，新的真实值只更新状态与误差统计。',
h('第一步　教主体推演，也教旧记忆纠偏')+
p('每个样本先把最近 96 个观测交给状态模型。更早的真实历史交给可学习滤波器。训练用最多 1,920 步历史的 FFT，在线按时间递推，二者的历史截断不同。记忆读出从零开始，把偏移加到推演输出。训练段的历史教师提供辅助信息。')+
math('联合预测 = 推演输出 + 记忆残差<br>训练目标 = 前缀损失 + 0.035 辅助损失 + 0.10 (水平损失 + 波形损失) + 0.20 MAE')+
p('梯度从同一个预测误差回到这条推演路径和滤波器。每项任务做三组配对训练。用 AdamW，常规任务的 96、192、336 步损失权重为 0.2、0.2、0.6，PEMS 只学 48 步。720 步由后续部署系统给出，不能标为这一分支直接训练的目标。')+
h('第二步　按验证误差保存权重')+
p('每两轮验证一次，以 0.45 log(水平误差) + 0.25 log(波形误差) + 0.30 log(MAE) 选最低点。同分取早。这里的规则仅适用于联合推演分支。训练中的水平和波形系数相同，两项相加恰好等于 MSE，真正的区别体现在选轮和最终融合。')+
h('第三步　拟合历史参照，固定校准与候选')+
p('用训练段的历史特征做带正则项的线性回归，得到多尺度、周期与分块三条参照。对分块矩阵保留前 16 个奇异方向。主体校准和候选读出沿用各自已经确定的规则。部署时保留多组权重和内部候选，没有把全系统塞进一次反向传播。')+
h('第四步　收到真值再调整信任程度')+
p('一段 12 步的真实观测已经完整到达，就可评估对应的历史修正。整条候选要等到对应预测长度走完才可评分。权重更新只用已经到达的反馈。没有证据时，外层直接采用主预测。')+
note('本轮整理使用已有模型，重新核对配置、实际输出和基线。完整联合训练协议见 evidence/joint_protocol.md。该协议记录早期配对训练，不覆盖后续全部工程步骤。'))

page('核心数学','在两个正交子空间中分配历史可信度','同一套分解贯穿候选纠偏、融合权重与评估，见 evoworld_lean/geometry.py 和 feedback.py。',
p('对每个变量的 12 步向量，定义 P = 11ᵀ/12，Q = I−P。P 把每一步替换为块均值，Q 留下零均值起伏。对更长的序列逐块使用相同投影。')+
math('ŷ = B + Σᵢ [ wᵢᴸ P(Rᵢ−B) + wᵢᵂ Q(Rᵢ−B) ]　　　　　　　　　(5)')+
p('B 是主预测。三条参照可在两个分量上使用完全不同的系数。每组权重非负，之和至多 0.8·n/(n+32)，其余留给主预测，n 为当前预测段已到期的抽样块数。没有反馈时两组权重都为零。')+
h('为什么水平与波形可以分开验证')+
math('P²=P，Q²=Q，PQ=0　 ⇒　 ||e||²/12 = mean(e)² + ||Qe||²/12　　(6)')+
p('e=ŷ−y。因为 P 和 Q 对称且互相正交，交叉项为零。因此只改变水平权重不会改变该块预测的去均值波形。该结论对固定候选和起点成立。MAE 不满足这个加法恒等式，必须另报。')+
h('从到期块得到权重')+
p('对 U∈{P,Q}，令 X 的三列为 U(Rᵢ−B)，d=U(y−B)，Z=[X,d]。历史上每个到期块贡献一个 4×4 加权矩阵，分变量、预测段和分量累积。')+
math('s² = 0.025 + mean(d²)　　 Ωⱼⱼ = 0.22 + 0.78s/(0.30s+|dⱼ|)<br>G = Σ ZᵀΩZ/12 = [ A, g  |  gᵀ, c ]<br>目标近似　min　wᵀ[A+(0.038c+10⁻⁹)I]w − 2gᵀw　，w ≥ 0')+
p('代码做两轮非负坐标更新，每轮按总和缩放，最后按样本量收缩。它是显式受限的近似求解，不保证得到精确最优解。Ω 由主预测残差确定。水平和波形使用不同权重，因此加权目标也不能直接等同于原始 MSE。')+
note('可核验的修正上界　令 ρ=0.8n/(n+32)。由三角不等式与正交性，||ŷ−B||² ≤ ρ² [maxᵢ ||PDᵢ||² + maxᵢ ||QDᵢ||²]。限制的是偏离主预测的幅度，不保证一定改善。'))

page('贡献边界','最值得验证的贡献是什么？','研究主张应集中在分量可信度如何随反馈到期而变化，保留现有方法已经解决的问题。',
h('已有工作与本模型的交集')+
table('相关方向|已有工作覆盖|本系统的具体选择',[
('深度状态空间模型 [8]','从历史估计状态与动态，推演未来。','把谱基、通道交换和分块相位推演写入主预测。'),
('CycleNet、TStruct [9,1]','利用可重复周期或跨变量共享结构。','历史轨迹被拆成均值与零均值残差，两者可信度可以不同。'),
('OneNet [10]','根据概念漂移在线组合预测。','用到期块的 4×4 统计矩阵分开控制两个投影。'),
('Proceed [11]','明确处理反馈延迟及概念漂移。','整段选择与分块读出有不同到期时间，权重更新不反传主体。'),
('MS-FLOW、CARNet [2,3]','压缩变量依赖或利用周期条件聚合。','对候选与主预测的差值进行有上界的分量修正。')],'left')+
h('适合论文的三个命题')+
p('<b>① 特定机制组合。</b>在同一个预测起点内，状态推演提供基础轨迹，三种历史证据只提交修正。两个正交分量各自使用已经到期的证据。论文应直接检验这种分离在水平漂移、季节错位下是否必要。')+
p('<b>② 两种反馈粒度。</b>长预测不必等到整段结束才获得局部证据。当前结构允许已经结束的子块先更新，同时保持整条轨迹选择的合法时序。可用同一输入预算逐一禁用两类反馈。')+
p('<b>③ 可检验的精简。</b>保留可解释的三种历史来源，通过低秩近似和去除重复队列缩减存储。低秩和正交投影本身是通用工具，贡献需要来自误差、开销和机制实验的一致结果。')+
note('现有资料支持以上实现差异，不能证明从未有人采用相似组合。最关键的反证实验是给竞争方法同样长的历史与到期反馈，比较经过同等调参的统一权重、分量权重和无反馈三种设置。'))

old=read('ablation/all.csv')
od={v['arm']:v for v in old}
path=[('原双策略综合版','both_base'),('去外层近期队列','both_noNear'),('再压缩分块矩阵','both_noNear+rank16'),('再减为两轮','both_noNear+rank16+two'),('再删保守修正','both_withoutSafe_noNear+rank16+two'),('再删延迟选择器','single_withoutSafe_noNear+rank16+two')]
page('结构消融','用效果决定哪些计算值得保留','沿用此前完整消融。132 组去重设置包含基线，本轮没有按数据集切换方案。',
table('逐步累加|MSE|MAE|水平|波形',[[s]+[num(float(od[k][m])) for m in metrics] for s,k in path])+
p('相对第一行，推荐版 MSE 下降 0.1831%，MAE 下降 0.0681%，水平下降 0.2820%，波形从 0.08680135 变到 0.08680099，实际可视为持平。均值通过事先设置的容差。ETTh1 的 720 步水平误差上升 0.4330%，是单长度最大相对回退。')+
h('为什么还保留三类记忆')+
table('单独移除|平均 MSE 变化|平均 MAE 变化|最差数据集的单项增幅',[[label,pct(float(od[k]['pct_MSE'])),pct(float(od[k]['pct_MAE'])),ds+'　'+pct(float(od[k]['max_task_pct']))] for label,k,ds in [('多尺度共享回归','both_noR','PEMS08'),('逐变量周期回归','both_noP','ETTm2'),('分块历史回归','both_noK','PEMS03')]])+
p('把 152×H 的分块回归矩阵替换为 152×16 和 16×H 两个因子。该组文件从 554.73 MB 降至 75.52 MB，保留这条参照并减少文件体积。总权重由 1,003.41 MB 降至 524.20 MB。')+
h('五项单线程 CPU 对照')+
table('数据集|原版每步 ms|精简版每步 ms|用时减少',[[n,f'{a:.2f}',f'{b:.2f}',f'{100*(1-b/a):.2f}%'] for n in tasks[:5] for a,b in [[np.median([float(r['cpu_ms']) for r in read('ablation/timing.csv') if r['task']==n and r['model']==k]) for k in ['reference','pruned']]]])+
note('既有测量在初始化后交替执行 60 次更新。各任务耗时取中位数。只覆盖以上五组，未测全量峰值内存。前后半段分开时，前半段四项略升，后半段才明显改善。'))

page('版本选择','精简版保留了多少精度？','同一批历史消融，先对预测长度等权平均，再对九个数据集等权平均。越低越好。',
table('同一设置下的成对成绩|MSE|MAE|水平|波形',[[title]+[f'{float(od[key][m]):.7f}' for m in metrics] for title,key in [('原双策略综合版','both_base'),('精简版 · 本仓库','single_withoutSafe_noNear+rank16+two'),('单策略 · 均值优先','single_withoutTrust_noNear+rank16+two+noLimit'),('四项不退下 MSE 最低','both_noNear+rank16+two+noLimit'),('全表 MSE 最低','both_withoutAbsolute_noNear+rank16+two+noLimit'),('全表 MAE 最低','both_noNear+rank32+noLimit')]])+
p('四项不退指四项九任务均值不高于第一行。原删减协议还要求任一任务、任一任务的单个长度各项回退不超过 0.25%、0.50%。同时过关的单策略中，精简版 MSE 最低。132 组里的两项最低值来自不同设置。')+
h('同一版并没有变差')+
p('这次重构只统一了水平和波形的计算。旧精简版与新代码抽查 376 份整条输出，哈希全部相同。对比原双策略综合版，精简版四项均值均略低。前面不同的胜场，来自对照论文、覆盖任务和判断标准的变化。')+
h('精度和简洁性的取舍')+
p('只要求四项均值不退，第三行是单策略中 MSE 最低的设置。它把信任候选换成保守修正，放宽历史权重上限，但 PEMS03 水平误差相对第一行上升 0.386%。第四行保留双策略，比精简版 MSE 再低 0.000279，MAE 低 0.000208。第五行的波形误差比第一行高 0.0072%。')+
h('怎样保存更高精度的结果')+
p('主仓固定精简版。另将第三至五行的原始推理配置做成独立快照，均使用同样的 28 份权重。按各自旧批量记录核对 376 个起点，除 PEMS08 外各数据集最大指标差异低于 10⁻⁵，PEMS08 最大差 0.000103。第六行保留逐长度结果，未重建模型。')+
note('精简版与后四行对所列公开最低线均为 4/9 个数据集双胜。第三行是 12/30 个长度双胜，另外四版均为 13/30。差别来自 Electricity 720 步，MAE 恰在舍入边界两侧。主版本保留精简版。'))

def benchmark(m):
    rec=[r for r in summary if r['method']==m]
    return [[m]+[str(r['both'])+'/'+str(r['n']) for tp in ['task','horizon'] for r in rec if r['group']==tp]]
summary=make()
def value(m,t,k='both'):
    r=next(r for r in summary if r['method']==m and r['group']==t)
    return str(r[k])+'/'+str(r['n'])
def macro(m):return np.mean([A[n,'Avg'][:2] if m=='Lean' else B[n,'Avg',m] for n in tasks],0)
page('实验协议','同起点实跑与公开读数分别回答什么？','9 个任务，55,975 个不同起点，191,596 条起点与预测长度配对。测试区间已用于历史研发。',
h('同数据实跑的四组公开结构')+
p('固定精简版，按公开代码的共享线性层结构，单独训练 Linear 与 NLinear。两者各取 96 和 720 步输入，九个数据集 30 组起点共拟合 120 个模型。每组使用同一份训练段标准化数据，所有合法训练窗口和变量共享带偏置的最小二乘解。NLinear 先减最后观测，输出再加回来。')+
table('本次实测|平均 MSE|平均 MAE|Lean 任务双胜|逐长度双胜',[[m]+list(map(num,macro(m)))+([value(m,'task'),value(m,'horizon')] if m!='Lean' else ['—','—']) for m in ['Lean']+local])+
p('拟合和预测在 CPU 上完成，线性方程经小规模显式设计矩阵核对。NLinear 720 在 ETTh2 的 96、192、336 步有更低 MSE，三处 MAE 仍是 Lean 较低。所有起点都纳入平均，不对单个起点作独立性假设。')+
h('测试区间与信息差异')+
table('任务|变量|训练截止|首目标|末界|有效起点¹',[[n,v['columns'],v['end_train'],v['first'],v['end_test'],counts[n,str(v['horizons'][0])]] for n,v in spec.items()])+
p('¹ 零基索引，右端不包含。按该任务最短预测长度计数。PEMS 的测试首段 96 行作历史。原始时间步对应的现实时间随采样频率改变。')+
note('匹配的是数据、目标和评分。Lean 有更长历史、固定多种子组合与在线反馈。对照每个长度独立拟合，用闭式解替代作者训练循环。不能据此断言同信息量、同算力或同训练方法下领先。'))

page('逐步长总览','领先集中在哪些预测长度？','按下表所列来源的逐指标最低值作参照。每个格子展示精简版的 MSE / MAE。',
grid()+h('短预测仍需改进')+
p('在七个长预测数据集上，96 步没有一项同时低于两条最低线。192、336、720 步双胜分别为 3、4、5 项。48 步只包含两个 PEMS，PEMS08 双胜，PEMS03 仅 MAE 更低。')+
p('按论文三位小数的半个末位再要求两项都领先超过 0.0005，双胜由 13/30 变为 12/30。变化来自 Electricity 的 720 步 MAE。该敏感性检查只反映舍入，不代表统计显著性。')+
note('这个趋势提示长距离上可能更受益于历史修正。不同长度的公开参照、有效起点和误差分布也同时变化，尚不足以证明原因。'))

def comp(n,h,m):
    if (n,h,m) not in B:return '—'
    return fmt(B[n,h,m],3)
def longtab(group):
    rows=[]
    for n in group:
        for j in [*map(str,spec[n]['horizons']),'Avg']:
            rows.append([n if j=='96' else '',j if j!='Avg' else '均值',fmt(A[n,j],4)]+[comp(n,j,m) for m in ['TStruct','DUET','PhaseFormer','Envelope']]+[tag(win(n,j,env))])
    return table('任务|H|Lean|TStruct|DUET|PhaseFormer|最低线|判定',rows,'dense')
page('原始读数　01','ETT 四个数据集的逐步长成绩','顺序为 MSE / MAE，越低越好。末列与所列公开记录逐指标最低线比较。',
longtab(tasks[:4])+h('小时级与分钟级的区别')+
p('ETTm1 和 ETTm2 按任务均值同时领先。两者的胜场集中在 192 步及以上。ETTh1 仍有明显差距。ETTh2 的 720 步双胜，但较短长度的 MSE 落后。')+
p('ETTh2 的低值来自 MS-FLOW 的 96 步输入实验，四个长度均值为 0.306 / 0.355。TStruct 公布均值为 0.331 / 0.381。两者的实验协议和训练方式不同。ETTm1 均值 MAE 采用 PRELUDE 的 0.366，不把它填入任何单步长。')+
note('普通表格保留论文精度，模型按未舍入数比较。任务均值优先采用论文公布值。它与四个已取整的逐长度值重新求均值可能略有不同。精确数值在 comparison.csv。'))
page('原始读数　02','天气、电力、交通与 PEMS','PEMS 为 48 步单独口径。没有把其他论文的四长度平均当作 48 步结果。',
longtab(tasks[4:7])+h('PEMS 的 48 步公开读数')+
table('模型|PEMS03|PEMS08',[[m]+[fmt(A[n,'48']) if m=='Lean' else comp(n,'48',m) for n in tasks[-2:]] for m in ['Lean','CARNet','PAMNet','MS-FLOW','VLBM','CvLoss']])+
p('Weather 的 MAE 为 0.249031，公开最低值为 0.249。按严格规则不算胜，差距小于取整精度。Traffic 的两项任务均值都未达到最低线。PEMS03 的 MSE 仍高于 CARNet 的 0.095。')+
note('CARNet 官方加载器用测试前的 96 步作上下文。按原始长度推算，PEMS03、PEMS08 首目标为 20967、14285。Lean 两者均晚 95 步。该表只支持公开数值对照。'))
page('论文对照','同一方法与跨论文最低线分开看','双胜要求 MSE、MAE 都严格更低。论文未给出相应步长时不计入分母。',
table('对照对象|按任务双胜|按长度双胜|MSE 更低¹|MAE 更低¹|留出舍入余量²',[[('逐项最低线' if m==env else m),value(m,'task'),value(m,'horizon'),value(m,'horizon','MSE_lower'),value(m,'horizon','MAE_lower'),value(m,'horizon','both_margin')] for m in [env,'TStruct','CARNet','MS-FLOW','DUET','PhaseFormer','GTR','TimeEmb','TQNet','CycleNet','PatchTST','DLinear','PAMNet','CvLoss','VLBM','iTransformer']])+
p('¹ 分母是有对应单个预测长度的记录数。² 双指标都比公布值低超过 0.0005。PatchTST 与 TQNet 在前七组采用 TStruct 原表，两个 PEMS 采用 PAMNet 原表。PRELUDE 在此研究只抽取了 ETTm1 的任务均值，不参与逐长度汇总。')+
h('如何理解 8/9')+
p('在 CARNet 一篇论文里，按九个任务比，精简版双胜 8 项。按 30 个长度比，双胜 29 项。换成 MS-FLOW 是 7/9 和 23/30。TStruct 不覆盖 PEMS，在它覆盖的七项上双胜 3 项。')+
note('跨论文最低线取每列最低的 MSE 和 MAE，可能分别来自不同模型。此处仅为列明来源的筛选结果。不能将 8/9 对单一模型的优势改写为 8/9 超过所有公开模型。'))

page('复现与审计','从真实观测到可复核的分数','独立仓库提供冻结权重、源码、逐起点损失、实跑对照、核验脚本及报告生成工具。',
h('四个复核入口')+
table('要核对的结果|在仓库根目录运行',[
('28 份权重','python -B -m evoworld_lean verify'),
('时序、投影、推理','python -B -m unittest discover -s tests -v'),
('逐起点聚合和论文对照','python -B tools/compare.py'),
('用原始数据重新推理','python -B study/replay.py --paths paths.json')],'left')+
p('大规模评估使用此前冻结主体和候选重放，所有可用起点都计分。本轮把融合和外层误差投影统一到 geometry.py，在九个原始数据集抽查 376 个起点，重构前后所有标准化输出的哈希逐一匹配。11 项单元测试均通过。')+
h('须保留在论文中的限制')+
p('<b>浮点与批量差异。</b>此前逐条推理和批量缓存有 375/376 个起点误差差异低于 10⁻⁵。PEMS08 第 44 个起点由于周期匹配近似并列，单点指标差约 0.00010。用单条结果替换该点，重算全部后续反馈，整段各项变化均低于 4×10⁻⁸。该检查与本轮重构前后的哈希检查不同。')+
p('<b>训练来源。</b>已有审计记录支持训练段统计和有关误差、可信度训练的时间截止。仓库不包含全部早期教师生成、模型训练与选型链条。已冻结的推理系统能够复评，不能据此宣称完整重训可复现或所有早期训练均已独立排除泄漏。')+
p('<b>测试复用。</b>以往多轮实验使用了相同测试区间，当前模型也据此精简。预测区间重叠，不能把 191,596 条记录当成独立样本。表中是描述性结果，没有据此计算显著性或声称盲测。')+
h('建议下一轮的最小验证')+
note('锁定参数与输入边界，用未参与开发的新时段和相同可见历史，比较无反馈、统一权重、分量权重。竞争模型允许相同到期信息和调参预算。先检查 ETTh2 的短期偏差及 ETTh1 的波形误差，再判断结构是否有独立学术增益。'))
refs=[
(ts+' · '+ar('2610.17864',18,'实验设置'),'七项的 28 组及均值。TStruct 固定 720 步，DUET 等有多长度选择。使用主比较表，未用消融表替换主结果。'),
(ms+' · '+ms2+' · '+link('https://proceedings.mlr.press/v306/zhang26at.html','PMLR'),'输入 96。采用附录两表的 30 组读数。'),
(car+' · '+link('https://github.com/adib3552/CARNet/blob/main/data_provider/data_loader.py#L483-L520','数据加载器'),'输入 96。九项对照与 PEMS 边界核对。'),
(ar('2605.02938',13,'PAMNet 表 7'),'只抽取 PEMS03、08 的 48 步及同表三种对照。'),
(ar('2606.02138',22,'VLBM 表 F.4'),'使用标准分布内交通实验，列顺序换为 MSE / MAE。'),
(ar('2608.05742',22,'CvLoss 表 9'),'采用两个 PEMS 的 48 步。测试起点无法确认一致。'),
(ar('2611.15155',11,'PRELUDE 表 II'),'补充 ETTm1 平均值。未从均值推算各预测长度。'),
(link('https://proceedings.neurips.cc/paper_files/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html','Deep State Space Models for Time Series Forecasting'),'已有深度状态空间预测。'),
(link('https://arxiv.org/abs/2409.18479','CycleNet'),'可学习的周期建模。'),
(link('https://arxiv.org/abs/2309.12659','OneNet'),'在线组合与概念漂移。'),
(link('https://arxiv.org/abs/2412.08435','Proceed'),'真实预测反馈到达存在时间差。'),
(link('https://arxiv.org/abs/2205.13504','LTSF-Linear')+' · '+link('https://github.com/cure-lab/LTSF-Linear/blob/main/models/Linear.py','Linear')+' · '+link('https://github.com/cure-lab/LTSF-Linear/blob/main/models/NLinear.py','NLinear'),'按共享结构独立拟合，优化器与原训练脚本不同。')]
page('来源与工具','哪些材料支撑哪些结论？','原始链接可点击。精确数值、表号和模型对应关系保存在 evidence/public.csv。',
'<ol>'+''.join('<li>'+a+'　'+b+'</li>' for a,b in refs)+'</ol>'+
h('研究记录')+
p('本报告采用定向文献检索，覆盖 arXiv、会议页面及公开代码。按目标变量、数据集、预测长度和两项指标可定位的原表收录。仅抽取本次列出的对照，不是穷尽式综述。搜索范围和未纳入原因见 SOURCES.md。')+
p('研究辅助工具采用 literature-review、scientific-critical-thinking、statistical-analysis、scientific-visualization、scientific-writing。来源为 Kassis, Agarwal, He, Patel &amp; Brueckner (2026), '+link('https://arxiv.org/abs/2609.00065','Scientific Agent Skills')+'，arXiv:2609.00065，查阅版本 v2。')+
note('本报告由 AI 辅助整理，作为研究工作稿。引用、作者贡献、训练材料授权与拟投稿件中的结果需由作者最终复核。'))

css="""@page{size:210mm 297mm;margin:0}*{box-sizing:border-box}body{margin:0;color:#132f43;background:#dce6ed;font:15px/1.69 "Microsoft YaHei",sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}section{width:210mm;height:296.6mm;padding:44px 48px 52px;position:relative;margin:24px auto;background:white;break-after:page}section:last-child{break-after:auto}b,strong,h2{color:#00695e}h1{margin:25px 0 9px;font-size:30px;line-height:1.3;letter-spacing:-1px}header,footer{font:700 12px/1.5 Arial,"Microsoft YaHei";color:#006c64;letter-spacing:.6px}header{padding-bottom:15px;border-bottom:2px solid #0b706a}header span,footer span{float:right}em{font-style:normal;color:#526a7d}footer{color:#587181;border-top:1px solid #c9d7df;position:absolute;left:48px;right:48px;bottom:25px;padding-top:10px}.sub{font-size:14px;color:#4c677a;margin-bottom:22px}h2{font-size:18px;margin:19px 0 8px}p{margin:11px 0}aside{margin:17px 0;background:#edf6f4;border-left:4px solid #00776f;padding:13px 16px;font-size:14px;line-height:1.75}.math{border-left:3px solid #4a6ab3;background:#f0f4ff;padding:11px 15px;color:#153e87;font:16px/1.7 "Cambria Math","Microsoft YaHei";margin:12px 0}svg{width:100%;height:auto;display:block}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;line-height:1.5}td,th{text-align:right;border-bottom:1px solid #dce6ea;padding:6px 5px}th{color:#234b61;background:#eaf2f6}td:first-child,th:first-child,.left td,.left th{text-align:left}.left td{padding:9px 6px}.left td:first-child{min-width:112px;color:#164e70;font-weight:600}.dense{font-size:11.6px;font-family:Arial,"Microsoft YaHei"} .dense td,.dense th{padding:4px 3px;white-space:nowrap}.dense tr:nth-child(5n){background:#f1f6f9;font-weight:700}.yes,.no,.one{font-weight:700;white-space:nowrap}.yes{color:#006a57}.no{color:#99450c}.one{color:#234ca7}.tiles{display:flex;gap:11px;margin:17px 0}.tiles div{flex:1;border-top:2px solid #209485;background:#f1f6f9;padding:12px}.tiles strong,.tiles small{display:block}.tiles strong{font:700 23px Arial;color:#112f45}.tiles small{font-size:12px;color:#476378;margin-top:6px}a{color:#15599f;text-underline-offset:3px}ol{padding-left:24px;font-size:14px}li{margin-bottom:10px;padding-left:3px}section:nth-of-type(9) td,section:nth-of-type(11) td,section:nth-of-type(14) td{padding-top:4px;padding-bottom:4px}nav{position:sticky;top:0;background:#112f45;text-align:center;padding:10px;z-index:8}nav a{padding:6px 16px;color:white;text-decoration:none}nav a:hover{background:#226973}section{scroll-margin-top:54px}@media print{body{background:white}section{margin:0}nav{display:none}}"""
page_html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>EvoWorld Lean · 架构及实证报告</title><style>'+css+'</style><body><nav>'+''.join(link(a,b) for a,b in [('#p1','结论'),('#p3','数学模型'),('#p6','训练'),('#p8','贡献'),('#p10','版本'),('#p12','逐步长'),('#p16','复核'),('explore.html','交互查表')])+'</nav>'+''.join(pages)+'</body></html>'
(P/'report.html').write_text(page_html,encoding='utf-8')
print('pages',len(pages))

