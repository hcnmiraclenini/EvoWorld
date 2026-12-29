# ETTh1 · 如果 z 只算一次，EvoWorld 和直接预测的 MLP 到底差在哪

**我的判断**　这条主干可以准确地叫作 **带结构化动力学解码器的直接多步预测模型**。其中确实有状态演化，尤其是 `rotate`。现有实现足以解释它受世界模型启发的地方，尚不足以把整个模型当作已经验证过的变压器环境模拟器。

这篇接着[上一份逐层推演](ETTh1_WorldModel逐层推演.md)读。仍用服务器 `EvoWorld-20261224` 的 `c733385` 和 `ETTh1` 的 `runtime.base.net`，只分析基础网络。下面所有油温数值都已换回原始单位。验证误差按训练段标准化后计算。末尾附完整复算代码。

## 1　先分清三个问题

| 你在问什么 | 这份代码能给出的回答 |
| --- | --- |
| 能不能把它看成一个从 96 步历史到 H 步输出的大函数？ | 能。给定预测长度，整个主干都可以展开成一次前向计算。 |
| 能不能把解码器直接换成一个线性层，输出一模一样？ | C 的波形头能。D 的前四项在算出 118 个系数后能合并成一个固定线性层。从输入状态到 D 的完整波形仍有非线性。 |
| 它是否学到了一个能延续、能更新、能用于新任务的系统状态？ | 相位可以在内部延续。真实观测到达后会重新编码。还需要验证两种状态之间的关系、跨任务用途与干预能力。 |

你说的“普通 MLP”可能包含好几层非线性。下文把比较对象分成两种。第一种是**固定同一编码器，只把最后一层换成直接输出**，这样容易分离解码器的贡献。第二种是允许从头训练、任意增加隐藏层的 MLP。下面关于单个 `Linear` 的证明只适用于第一种。没有做从头训练两套网络的性能比较。

## 2　把同一份历史交给三种预测头

取 `raw[11520:11616]`，即 2017-10-24 00:00 至 10-27 23:00。预测第一个未知时刻 10-28 00:00 起的未来。以 10-28 05:00 为例，油温是第七个通道，第六个未来点的索引是 `[0,6,5]`。

```text
过去 96 小时 × 7 变量
         │
         ▼
Scene.inputs → observe → z [1,7,128]、u [1,7,32]、level 和 s
         │
         ├─ 普通直接头   z → Linear(128,H)                   → y
         ├─ 原有 C 头    z → Linear(128,96) → 固定 B         → y
         └─ 原有 D 头    z,u → 118 个系数 × 固定 T ＋ 相位项  → y
                                                              │
                                                level + s × y ┘
```

这里每行代表一个通道。`level` 和 `s` 沿未来时间广播。ETTh1 的 `offset=0`。比较数学结构时先看去掉这两个公共量后的波形 `y`。完整的历史到预测映射还含局部标准化、残差 MLP、图混合等非线性运算。

源码按这个顺序读。[编码器与预测层定义](../evoworld_lean/engine/base/world.py#L90-L132) → [observe](../evoworld_lean/engine/base/world.py#L166-L178) → [forward](../evoworld_lean/engine/base/world.py#L222-L245) → [rotate](../evoworld_lean/engine/base/world.py#L180-L220)。

### 2.1　普通直接头如何预测第 6 小时

```python
head = torch.nn.Linear(128, H)      # 七个通道共用
y = head(z)                         # [1,7,H]
pred = level + s*y
y6 = z[0,6] @ head.weight[5] + head.bias[5]
```

每个未来位置有一行 128 维权重。第 6 小时用第 6 行，第 7 小时用第 7 行。两行可以自由调整，模型仍然能通过共享 `z` 学到相关性。架构没有写死两行一定要满足哪种衰减或周期关系。

### 2.2　你的 C 头能精确合并为上述形式

[第 243 行](../evoworld_lean/engine/base/world.py#L243) 中 ETTh1 走 `dyn=False`。

```python
y_C = net.c(z) @ net.B
# z: [1,7,128]   net.c(z): [1,7,96]   B: [96,H]
```

设 `net.c(z) = z @ W.T + b`。乘法分配律给出

```text
(z @ W.T + b) @ B = z @ (B.T @ W).T + B.T @ b
```

把两个矩阵提前相乘，推理时就能直接用一个层实现。

```python
W_direct = net.B.T @ net.c.weight          # [720,128]
b_direct = net.B.T @ net.c.bias            # [720]
y_C_folded = F.linear(z, W_direct, b_direct)
```

这一步不需要拟合。实测 OT 第 6 小时折叠前后都是 **10.293341**。本窗口全部 `7×720` 个标准化预测值，最大绝对差 `2.38×10⁻⁶`，来自浮点乘加顺序。

**两种写法推理等价，训练时允许调整的范围不同。** 直接头的第 6 行自由学习，C 头的第 6 行由 `B[:,5]` 去组合共享的 96 行权重。改动一个模式系数，会按同一条曲线影响多个未来点。比如 `H=720` 时，自由输出层有 `128×720+720=92,880` 个可训练数。C 头有 `128×96+96=12,384` 个，波形落在 `B` 行向量张成的至多 96 维空间内。整个编码器与其他头不计入这两个数。

### 2.3　你的 D 头前四项也能合并

[第 225–238 行](../evoworld_lean/engine/base/world.py#L225-L238) 先生成以下系数。

| 分支 | 系数的个数 | 随历史变化的部分 | 预先生成的表 |
| --- | ---: | --- | --- |
| 模式 | 96 | `d(z) × (1 + 0.75 tanh(storage([z,u])))` | `B` |
| 慢变化 | 8 | `drive(z) × tanh(drift([z,u]))` | `hold` |
| 衰减 | 6 | `speed × g` | `decays` |
| 冲击 | 6 | `jump × (1-g)` | `delta` |
| 跨通道交换 | 2 | `send、receive` 和 `U` 的联合结果 | `exchange` |

把系数在最后一维拼起来，曲线表在第 0 维拼起来。

```python
p = torch.cat([coef, 0.22*slow, 0.38*speed*g,
               0.38*jump*(1-g), 0.23*shared], dim=-1)    # [1,7,118]
T = torch.cat([net.B, net.hold, net.decays,
               net.delta, net.exchange], dim=0)          # [118,720]
y_D = p @ T + net.rotate(z)
```

所以前四项可以写成 `F.linear(p, T.T, bias=None)`。加回相位和尺度后，与正式 D 最大绝对差为 `7.15×10⁻⁷`。118 是系数个数，有些曲线相关，不能据此声称有 118 个独立物理因素。

你可以把 `T` 看成对未来变化方式的限制。以 16 小时衰减为例，第 6 小时 `j=5` 取 `0.731616`，第 7 小时的数值等于 `0.731616 × exp(-1/16) ≈ 0.687289`。换一段历史，模型可以改变这个模式的系数，两个时间点的比值由这个模式的公式决定。**总预测**是许多模式之和，没有这样的单一比值约束。

[set_h 和 powers](../evoworld_lean/engine/base/world.py#L143-L164) 允许按预测长度生成时间表。把 336 步延长到 720 步时，基础 `B` 还经过 [stabilize](../evoworld_lean/engine/base/world.py#L254-L268) 的周期锚定与收缩。因此后 384 列多了一条人为外推规则。能生成更长序列和能在更远处保持准确度是两个分别要验证的问题。

### 2.4　为什么不能再把整个 D 合成一个 Linear

`p` 对 `z,u` 的计算含门控乘法、`sigmoid`、`tanh` 和跨通道投影。相位还有三角函数。这里做一个非常简单的反证实验。

取相隔 12 小时的两个真实窗口，分别编码为 `v₁=(z₁,u₁)` 和 `v₂=(z₂,u₂)`。如果波形头 `f` 是单个带偏置的线性层，那么对任何输入都必须有

```text
f((v₁+v₂)/2) = (f(v₁)+f(v₂))/2
```

| 波形头 | OT 第 6 小时，先平均输入再预测 | OT 第 6 小时，先预测再平均 | 全部位置最大差 |
| --- | ---: | ---: | ---: |
| C | 0.263709 | 0.263709 | 0.00000089 |
| D | 0.333186 | 0.202653 | 0.189334 |

这里刻意取两个隐藏向量的中点来检查函数性质。这个中点未必对应一段真实历史。结果排除了对整个隐藏输入空间用单个仿射层精确替代 D 波形头。多层非线性 MLP 同样可以不满足中点等式，因此这个实验只能区分仿射和非线性，**不能用来认定世界模型**。

## 3　z 只算一次，谁在往前走

一个最小的例子就能说明问题。编码器看一段历史，给出当前位置 `p₀` 和速度 `v₀`。写定 `pₙ₊₁=pₙ+v₀`，就可以推进任意步。也可以直接算 `pₙ=p₀+n·v₀`。两种写法对应同一个运动模型。编码器调用次数和 Python 是否出现 `for` 都不能判断系统是否有状态转移。还要看被推进的量代表什么、能否用同一条转移规律继续预测。

**在你的工程里，`z` 更适合叫历史上下文。** `state = cat([z,u])` 是本次预测的条件，`storage` 和 `drift` 各读取一次。搜索 [forward](../evoworld_lean/engine/base/world.py#L222-L245) 找不到将 `state` 更新成下一时刻 160 维向量的代码。

### 3.1　相位是可以单独续推的内部状态

[rotate](../evoworld_lean/engine/base/world.py#L180-L220) 中，`turn(z)` 给每个通道生成六组振荡器。每组有三层初始相位 `a,b,c`、三项增量 `A,B,C` 和两项耦合 `k,r`。人指定公式，训练得到的 `turn` 根据当前历史决定这一轮的具体参数，`pulse` 学习怎样把所有相位变回 12 个小时的波形。

```python
def step(phase, ctrl):
    a,b,c = phase
    A,B,C,k,r = ctrl
    a = a + A
    b = b + B + k * torch.tanh(1.5 * a.sin())
    c = c + C + r * torch.tanh(b.sin() + 0.5 * a.cos())
    return a,b,c
```

同一段 96 小时输入，OT 第一个振荡器的真实数值如下。

| 时刻 | a | b | c |
| --- | ---: | ---: | ---: |
| 由历史初始化 | −0.842816 | 1.123573 | 2.723452 |
| 第一次 step，读出未来 1–12 小时 | −0.758121 | 1.259097 | 6.128560 |
| 第二次 step，读出未来 13–24 小时 | −0.673427 | 1.399654 | 9.537768 |

我在第一块结束时只保留相位和 `ctrl`。再做一步，使用上一个块和本块的相位经 `pulse` 读出第二块。无需再次编码过去的 96 小时。与默认并行实现第 13–24 小时的相位项最大差 `1.49×10⁻⁸`。这是一次**相位分支**续推验证，其余四项和水平仍有各自需要的量。

同一组增量和耦合也会随初始窗口改变。把起点从 `11604` 移到 `11616`，OT 第一组 `A` 从 `0.047464` 变到 `0.084695`，`k` 从 `0.316908` 变到 `0.121900`。所以这条分支的动力学由人规定形式、由网络确定随输入而变的取值。它是否符合变压器真实运行机制，还需要单独证据。

### 3.2　再看同一个油温点

| 预测方式 | 10 月 28 日 05:00 的油温 |
| --- | ---: |
| 同一编码器接新拟合的直接线性头，训练跨度 336 | 10.360049 |
| 原始 C 头，折叠前后相同 | 10.293341 |
| D 只保留基线和前四项 | 10.156431 |
| D 保留振荡，但将相位间耦合 `k,r` 置零 | 10.147939 |
| 原始 D | **10.150936** |

这个点的相位项合计贡献 `−0.005497`。若调用 `net(inp,off=True)`，只关掉耦合，振荡仍在。想完全移除整条相位项，用 `d - s*net.rotate(z)`。原始 C 和 D 还使用不同的 `self.c`、`self.d` 权重，所以 `D−C` 无法代表相位的贡献。

## 4　为什么“世界模型”需要多解释一句

### 4.1　区别在你声称模型学会了什么

- **预测任务**要求在只看到过去 96 小时的情况下，给未来每个时刻一个好的预测。直接 MLP 和你的主干都能用相同的输出误差训练。
- **状态推演**要求能明确指出可继承的内部变量与推进规则。你的衰减模式可写成闭式递推，相位可以直接续推。这是与世界模型有联系的地方。
- **环境建模**还需要说明推进后的状态能否代表系统之后会处于的情形，能否支持进一步预测、更新或其他用途。如果声称能模拟人为调负荷的后果，还得有相应的动作输入、干预数据或可辩护的识别假设，以及独立验证。

有三篇原始资料可以用来划清概念。

1. [N-BEATS，第 3.3 节及公式 3](https://arxiv.org/pdf/1905.10437) 的可解释版本也让全连接网络预测系数，再用傅里叶基函数生成季节波形。你前四项的部分思想与这种基函数展开相近。只强调“网络输出曲线系数”无法充分区分世界模型与已有预测模型。
2. [Dreamer，公式 1 与公式 9](https://arxiv.org/pdf/1912.01603) 明确区分根据观测估计状态、根据旧状态和动作推进状态、从状态预测奖励等任务，还使用内部轨迹学习行为。你的独立 `WorldModel.forward` 没有动作和行为学习路径。
3. [V-JEPA 2 原文](https://arxiv.org/abs/2506.09985) 区分从视频学习预测性表征和进一步训练动作条件模型。研究观测型时序时，缺少动作接口本身不必一票否决，但能提出的能力主张相应受限。

以 ETTh1 为例，现有接口能回答“按已有历史，今晚油温预计多少”。若问“从明天 8 点起主动改变某项负荷，其他条件保持一致，油温会怎样”，当前输入没有单独的未来动作序列。修改过去某列再跑一次可以检验敏感性，无法据此识别真实干预效应。

### 4.2　仓库里有两个不同的时间推进过程

| 在哪里看 | 时间为什么往前走 | 更新了什么 |
| --- | --- | --- |
| [world.py 的 rotate](../evoworld_lean/engine/base/world.py#L180-L220) | 本次预测内部经过了一个 12 小时块，无新观测 | 三层相位，控制量在当前预测内保持固定 |
| [world_state.py 的 update](../evoworld_lean/world_state.py#L140-L150) 和 [stream.py](../evoworld_lean/engine/stream.py#L130-L164) | 真实的新一行到达 | 历史、记忆、已到期误差和选择状态，再生成新预测 |

仓库[统一接口报告](../reports/world_model_report.md) 的大状态 `Wₜ` 描述了有记忆的在线预测系统。`update(observation)` 需要一行真实观测。把这些内容统一存为状态便于工程复现，无法据此推出已经学会了在没有真实观测时自主更新整套 `Wₜ`。

另一个容易误读的词是 `update`。[world.py 第 172 行](../evoworld_lean/engine/base/world.py#L172-L178) 的 `update=self.value(z)` 为本次预测产生 32 维修正。[第 244 行](../evoworld_lean/engine/base/world.py#L244) 的辅助目标是当前历史的 `tanh(6×aux)`。[遗留训练脚本](../../EvoWorld-history/说明/研究证据/train.py#L41-L45) 中可以看到 C、D 的预测损失和辅助损失。它们会通过反传训练相位等相关参数，但这几处没有直接约束“预测 12 小时后的相位与那时重新编码出的相位接近”。没有显式一致性损失也不能单独证明模型没有学到状态。

### 4.3　一个实际的对照，内部推进后与重新观测后有多像

把 `11616` 当成同一目标时刻。两条路径都能给出 OT 第一组相位。

- 在 `11604` 只用当时已知的历史，推演一块，得到 `(1.613360, −1.410171, 0.138006)`。
- 到 `11616` 已经看到真实的 12 行新观测，重新编码最近 96 行，得到 `(−0.842816, 1.123573, 2.723452)`。

为避免相差整圈造成误判，在第 5 节相同的 2,545 个验证起点上，算每个相位角的 `cos(预测相位 − 重新编码相位)`，再平均。1 表示方向完全相同，0 表示平均余弦为零，−1 表示完全相反。这个诊断是本次为理解模型额外设计的，并非仓库原有评价指标。

| 对目标起点 i 的相位估计 | 七通道平均 | 只看 OT |
| --- | ---: | ---: |
| 保持 `i−12` 的初始相位 | 0.1447 | 0.1585 |
| 用 `i−12` 的初始相位推进一块 | 0.1876 | 0.1670 |
| 直接取 `i−24` 同一钟点的初始相位 | 0.5883 | 0.4137 |

推进一步比保持原值更接近重新编码的相位。前一天同一钟点的相位与当前更接近。三者都只用在 `i−12` 当时已经可获得的历史，`i` 的新观测只用于构造比较目标。

**这是一项内部一致性检查。** 重新编码的相位也来自模型，无法当作变压器的真实状态。新观测会带来信息，多个相位组合也可能读出相似波形。表格无法直接判断相位是否“正确”，更不能把余弦值当作准确率。目前比较保守的解释是，模型学会了用相位生成有用的波形，跨预测起点复用这套相位的证据仍有限。

## 5　换成直接输出头究竟会怎样

为了分开“数字是否更好”和“结构有什么区别”，我只在内存里加了两个读出对照。没有改动工程代码、现有权重或官方结果。以下仅分析 ETTh1 基础主干。

**数据与口径**　输入长 96，预测长 336。训练目标位于 `[0,8640)`，起点 `96…8304`，共 8,209 个。验证目标位于 `[8640,11520)`，起点 `8640…11184`，共 2,545 个。每个起点只取之前的 96 行。验证第一个起点可以用训练段末尾的观测。误差对起点、通道、时间等权平均。第一列只看同一批 336 步轨迹的前 96 个位置。单点示例 `11616` 不在这两组拟合和验证起点中。

| 方法 | 前 96 步 MSE | 336 步 MSE | 336 步 MAE | 只看 OT 的 336 步 MSE |
| --- | ---: | ---: | ---: | ---: |
| 冻结编码器 ＋ 直接线性头，最小二乘 | 0.724213 | 1.281386 | 0.757323 | 0.140451 |
| 同一最小二乘解，限制在 B 的稳定方向 | 0.724065 | 1.280746 | 0.757018 | 0.140281 |
| 原模型的 C | 0.727711 | 1.283541 | 0.758189 | 0.138298 |
| 原 D，扣除整个相位分支 | 0.721894 | 1.278991 | 0.755165 | 0.138090 |
| 原 D，关闭相位间耦合 | 0.721601 | 1.278843 | 0.754886 | 0.138148 |
| 原 D 完整主干 | 0.721535 | 1.278728 | 0.754817 | 0.138136 |

### 如何读这张表

- **先比前两行。** 它们共用训练样本、编码器和平方误差目标。对时间形状加限制后，验证 MSE 降约 0.050%。这能单独检验这项限定在本数据段的方向与量级。
- **再比直接头和 D。** D 的 336 步 MSE 低约 0.207%。新直接头使用已为原网络训练的表示，原 D 使用发布权重，两者训练目标与优化过程不同。这个对照说明同一份表示上直接输出已经能做到很接近，无法推断从头训练的普通 MLP 会落后多少。
- **最后只看 D 内部。** 保留完整相位比扣掉相位的总 MSE 低约 0.021%，OT 单通道的 MSE 反而高约 0.033%。`off=True` 与完整 D 的总 MSE 只相差约 0.009%。这组小差距没有做显著性检验。推理时关闭某一项也与删去该项重新训练不同。

验证窗口高度重叠，历史选轮也可能使用过该数据段。这些数字只适用于架构诊断，独立盲测、端到端重训对比和整个 EvoWorldLean 服务需要分别评估。请勿与[系统级结果表](../reports/comparison.csv)直接横比。

### 两个读出对照如何求出

沿用 `level、s`，将每个通道的输入写成 `f=s×[z,1]`，把预测目标写成 `y_true−level`。汇总所有训练起点和通道，用双精度最小二乘拟合共享的 `[129,336]` 矩阵。最后一行负责偏置。这等价于冻结特征提取后单独拟合一个 `Linear(128,336)`。

第二行只改变允许输出的时间方向。对 `B[96,336]` 做奇异值分解，使用 `最大奇异值 × 336 × float32机器精度` 作为容差，保留 86 个稳定方向组成正交行矩阵 `V`。将直接头的权重右乘 `V.T @ V`，得到这一子空间内平方误差最小的投影解。数值秩随容差变化，96 个系数与 86 个稳定方向可以并存。这个控制头与原有 C 的训练方式不同。

## 6　接下来最值得验证的事

如果研究问题是**约束轨迹能否改善预测**，最干净的实验是在同一训练程序里分别训练直接线性头、参数量相近的非线性 MLP 头、固定基函数头、D 去相位、完整 D。统一历史、损失、种子、选轮和参数预算，分别报告近端、远端与跨数据集结果。还应加入“同样 118 个系数，曲线表自由学习”的对照，把低维分解和人工动力学的作用分开。

如果研究问题是**是否学到了可复用的预测状态**，可以优先测试一个更直接的任务。给定同一个起点，让状态只推进 12 小时，丢弃已读出的预测块，保留推进后状态与必要的固定上下文。从这个状态继续预测，再用真实的下一段观测评价。用同一套读出比较保持不动、前一天同钟点、推进状态三种输入。进一步尝试把新观测融合到预测状态，并比较与从完整窗口重新编码的差距。单纯把一次输出切成两段，或仅改写成 `for` 循环，检验不了这个能力。

**可以对老师这样解释**

> 我现在做的是直接多步预测。模型对最近 96 小时编码一次，前四个分支预测一组共享时间基函数的系数，另一个分支从历史估计振荡器的初值、增量和耦合，再每 12 小时更新相位。与自由输出的 MLP 相比，主要差别是我显式限定了不同预测距离之间的关系。我借鉴了世界模型里从观测估计状态和无新观测推演的思路。现有证据能证明内部相位可以续推，尚未证明它能跨窗口持续代表设备状态，也没有验证改变负荷后的干预预测。

## 7　在服务器复算

在服务器的项目目录执行下面的命令。脚本使用 CPU，只在内存中拟合直接头和投影对照。不会保存权重。先运行单窗口的 720 步验证，再把当前进程的基础网络切到 336 步进行诊断。若调整编码器或模型版本，应重新核对脚本和结果。

```bash
cd '/root/data3/huangchanni/moe/ts_restart/时序系统调研/EvoWorld-20261224'
sed -n '/^# COMPARE_BEGIN$/,/^# COMPARE_END$/p' '架构学习/ETTh1_MLP与世界模型.md' | \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/data1/anaconda3/bin/python -B -
```

```python
# COMPARE_BEGIN
import numpy as np
import torch
import torch.nn.functional as F
from evoworld_lean import EvoWorldLean

torch.set_num_threads(1)
torch.set_grad_enabled(False)
t, ot = 11616, 6
model = EvoWorldLean("ETTh1")
ex = model._engine.experts
rt = ex.api.runtime
base = rt.base
scene, net = base.d, base.net
mu, std = ex.p["mu"], ex.p["std"]
raw = np.loadtxt("data/ETTh1.csv", delimiter=",", skiprows=1,
                 usecols=range(1,8), max_rows=t, dtype=np.float32)
X = (torch.from_numpy(raw) - mu) / std
assert net.H == 720 and not net.dyn and not net.training
def inputs(origins):
    windows = X[origins[:,None] + torch.arange(-96,0)]
    return scene.inputs(rt.set_histories(windows), net.H)

def err(a,b):
    return (a-b).abs().max().item()
def close(a,b):
    torch.testing.assert_close(a,b,rtol=2e-5,atol=1e-5)
    return err(a,b)

inp = inputs(torch.tensor([t]))
z, level, s, offset, _, u = net.observe(inp)
c, d, _ = net(inp, compare=True)
def oil(pred, h):
    return (pred[0,ot,h-1]*std[ot]+mu[ot]).item()
# Fold the C head and the four non-phase branches of D.
W = net.B.T @ net.c.weight
b = net.B.T @ net.c.bias
folded_c = level + offset + s*F.linear(z,W,b)
print("fold C", W.shape, b.shape, close(c,folded_c))
print("C OT +6", oil(c,6),oil(folded_c,6))
state = torch.cat([z,u],-1)
coef = net.d(z)*(1+0.75*net.storage(state).tanh())
slow = net.drive(z)*net.drift(state).tanh()
g = (net.feedback(z)+net.value_gate(u)).sigmoid()
speed,jump = net.motion(z).chunk(2,-1)
v = net.send(z)
gate = net.receive(z).sigmoid()*(0.5+g[...,:2])
shared = (net.U @ (net.U.T @ v))*gate
p = torch.cat([coef,0.22*slow,0.38*speed*g,0.38*jump*(1-g),0.23*shared],-1)
T = torch.cat([net.B,net.hold,net.decays,net.delta,net.exchange],0)
rot = net.rotate(z)
d4 = level + offset + s*(p@T)
print("fold D",p.shape,T.shape,close(d,d4+s*rot))
print("OT h, C, D4, off, D")
off = net(inp,off=True)
for h in (1,6,12,13,24,96,336,720):
    print(h,*[round(oil(y,h),7) for y in (c,d4,off,d)])
print("OT+6 phase",float(rot[0,ot,5]*s[0,ot,0]*std[ot]))
print("OT+6 to +7 decay",net.decays[2,5:7].tolist())
# Save only the phase state and controls. Advance one block at a time.
def initialize(zz):
    q = net.turn(zz).unflatten(-1,(8,6)).tanh()
    abc = (torch.pi*q[...,:3,:]).unbind(-2)
    ABC = (net.omega + 0.035*q[...,3:6,:]).unbind(-2)
    return abc, (*ABC,0.20+0.13*q[...,6,:],0.29+0.18*q[...,7,:])
def one_step(abc, ctrl):
    a,b,c = abc
    A,B,C,k,r = ctrl
    a = a + A
    b = b + B + k*(1.5*a.sin()).tanh()
    c = c + C + r*(b.sin()+0.5*a.cos()).tanh()
    return a,b,c
def read(abc):
    phase = torch.cat(abc,-1)
    return net.pulse(torch.cat([phase.cos(),phase.sin()],-1)).tanh()
def block(prev,nxt):
    w0,w = read(prev), read(nxt)
    wave = w[...,:12]
    return (0.14+0.06*w[...,13:])*(wave-wave.mean(-1,True))+0.12*(w[...,12:13]-w0[...,12:13])
abc0,ctrl = initialize(z)
abc1 = one_step(abc0,ctrl)
abc2 = one_step(abc1,ctrl)
print("OT group 0 a,b,c")
for abc in (abc0,abc1,abc2):
    print([round(q[0,ot,0].item(),7) for q in abc])
print("check blocks 1,2",close(rot[...,:12],block(abc0,abc1)),
      close(rot[...,12:24],block(abc1,abc2)))
# Illustrative simulated change to one internal variable, no change to data or parameters.
alt = tuple(q.clone() for q in abc1)
alt[0][0,ot,0] += 0.1
alt2 = one_step(alt,ctrl)
effect = (block(alt,alt2)-block(abc1,abc2))[0,ot]*s[0,ot,0]*std[ot]
print("change in OT block 2 for +0.1rad internal phase",effect.tolist())

# Test a single affine-readout hypothesis on the residual waveform, with scale and level removed.
def wave_at(zz,uu):
    st = torch.cat([zz,uu],-1)
    a = net.d(zz)*(1+0.75*net.storage(st).tanh())
    slow = net.drive(zz)*net.drift(st).tanh()
    g = (net.feedback(zz)+net.value_gate(uu)).sigmoid()
    speed,jump = net.motion(zz).chunk(2,-1)
    gate = net.receive(zz).sigmoid()*(0.5+g[...,:2])
    sh = (net.U @ (net.U.T @ net.send(zz)))*gate
    return (a@net.B + 0.22*(slow@net.hold) +
            0.38*((speed*g)@net.decays+(jump*(1-g))@net.delta) +
            0.23*(sh@net.exchange) + net.rotate(zz))
close(d, level + offset + s*wave_at(z,u))
z2,_,_,_,_,u2 = net.observe(inputs(torch.tensor([t-12])))
for name,head in [("C",lambda zz,uu:net.c(zz)@net.B),("D",wave_at)]:
    mid = head((z+z2)/2,(u+u2)/2)
    avg = (head(z,u)+head(z2,u2))/2
    print("midpoint",name,err(mid,avg),mid[0,ot,5].item(),avg[0,ot,5].item())
abc_old,ctrl_old = initialize(z2)
abc_old_next = one_step(abc_old,ctrl_old)
print("OT group 0 prior vs re-encoded, +12h")
print([q[0,ot,0].item() for q in abc_old_next])
print([q[0,ot,0].item() for q in abc0])
print("A, B, C, k, r: old & now")
for controls in [ctrl_old,ctrl]:
    print([q[0,ot,0].item() for q in controls])

# Frozen-encoder diagnostic. Fit only in-memory readouts on the training segment.
H, A, V = 336, 8640, 11520
assert int(ex.p["a"]) == A and int(model.first) == V
base.resize(H)
def design(z,s):
    return (s.double()*torch.cat([z,torch.ones_like(s)],-1).double())
def truth(ii):
    return X[ii[:,None]+torch.arange(H)].transpose(1,2).double()
train, val = torch.arange(96,A-H+1),torch.arange(A,V-H+1)
print("n_train, n_val",len(train),len(val))
XX,XY = torch.zeros(129,129,dtype=torch.double),torch.zeros(129,H,dtype=torch.double)
for ii in train.split(96):
    zz,ll,ss,oo,_,_ = net.observe(inputs(ii))
    feats = design(zz,ss).flatten(0,1)
    target = (truth(ii)-ll.double()-oo).flatten(0,1)
    XX += feats.T @ feats
    XY += feats.T @ target
print("cond(XX)",torch.linalg.cond(XX).item())
# All 7 channels and all origins share one linear head, including bias.
direct = torch.linalg.solve(XX,XY)
print("normal eq residual", ((XX@direct-XY).norm()/XY.norm()).item())
# Control: constrain outputs to numerically stable directions in the B row space.
_,sing,vh = torch.linalg.svd(net.B.double(),full_matrices=False)
print("B min,max singular values",sing[-1].item(),sing[0].item())
tol = sing[0]*max(net.B.shape)*torch.finfo(net.B.dtype).eps
vh = vh[sing > tol]
print("rank used",len(vh),"absolute tol",float(tol))
restricted = (direct @ vh.T) @ vh
stats = {}
ferr = 0.
for ii in val.split(64):
    data = inputs(ii)
    zz,ll,ss,oo,_,_ = net.observe(data)
    feats = design(zz,ss)
    c0,d0,_ = net(data,compare=True)
    phase = net.rotate(zz)
    noc = net(data,off=True)
    c_f = ll + oo + ss*F.linear(zz,net.B.T@net.c.weight,net.B.T@net.c.bias)
    ferr = max(ferr,close(c0,c_f))
    preds = {"direct_LS":ll.double()+oo+feats@direct,
             "basis_LS":ll.double()+oo+feats@restricted,
             "C":c0, "D_no_phase": d0-ss*phase, "D_no_coupling":noc, "D":d0}
    yy = truth(ii)
    for name,pred in preds.items():
        diff = pred.double()-yy
        stats.setdefault(name,torch.zeros(5,dtype=torch.double))
        stats[name] += len(ii)*torch.stack([
            diff[...,:96].square().mean(),diff.square().mean(),diff.abs().mean(),
            diff[:,ot].square().mean(),diff[:,ot].abs().mean()])
print("max val C fold err",ferr)
print("val: MSE96, MSE336, MAE336, OT_MSE336, OT_MAE336")
for name,vec in stats.items():
    print(name,*[f"{v:.9f}" for v in vec/len(val)])
single = inputs(torch.tensor([t]))
zz,ll,ss,oo,_,_ = net.observe(single)
print("sample direct OT+6",oil(ll.double()+oo+design(zz,ss)@direct,6))
print("sample basis OT+6",oil(ll.double()+oo+design(zz,ss)@restricted,6))
print("sample D336 vs 720",err(net(single),d[...,:H]))

torch.set_printoptions(precision=7)

# Representation diagnostic on the 2545 validation origins, not a forecasting loss.
def aligned(q1,q2):
    return (torch.stack(q1,-2)-torch.stack(q2,-2)).cos().double()
tot = torch.zeros(3,3,dtype=torch.double)
ot_tot = torch.zeros_like(tot)
for ii in val.split(64):
    zold = net.observe(inputs(ii-12))[0]
    znew = net.observe(inputs(ii))[0]
    aold,ctl = initialize(zold)
    anew,_ = initialize(znew)
    day,_ = initialize(net.observe(inputs(ii-24))[0])
    for r,pred in enumerate([aold,one_step(aold,ctl),day]):
        sim = aligned(pred,anew)
        tot[r] += sim.sum(0).mean((0,2))
        ot_tot[r] += sim[:,ot].sum(0).mean(-1)
print("phase similarity hold,step,prior-day rows; columns a,b,c")
print(tot/len(val),tot.mean(1)/len(val),ot_tot.mean(1)/len(val))
# COMPARE_END
```
