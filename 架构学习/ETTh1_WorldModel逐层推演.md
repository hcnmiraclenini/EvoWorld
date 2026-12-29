# ETTh1 的 96 小时如何变成一条未来曲线

**跟着一次真实的 `WorldModel.forward` 读代码**　｜　`EvoWorld-20261224` · `c733385` · CPU · 推理模式

先把这个函数想成接收一张 `96 行 × 7 列` 的表。它先给每个通道生成一份当前状态，再用这份状态决定未来曲线的基准高度、各种衰减与振荡的强度、跨通道的影响和相位。把同一个通道在不同预测距离上的值排起来，就得到它的轨迹。

**最重要的区别在循环变量。** 这条主干只编码一次历史。前四项把系数乘上按时间排好的曲线表，第五项每 12 小时推进一次相位。没有把第 1 小时预测出来的油温塞回历史再预测第 2 小时，也没有让整条 128 维向量循环 720 次。

本文只追踪 `model._engine.experts.api.runtime.base.net` 的 **D 输出**。你可以对照 [world.py 的 forward](../evoworld_lean/engine/base/world.py#L222-L245) 阅读。先读到第 6 节就能复算一个预测点。第 7 节区分参数来源，最后有可执行的核对脚本。整套服务另见[架构总览](README.md)。

## 1　固定这一次预测

| 项目 | 本次用值 |
| --- | --- |
| 数据 | [data/ETTh1.csv](../data/ETTh1.csv)，按小时，日期只用来定位 |
| 输入列 | `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`。油温 OT 的 Python 下标为 6 |
| 历史窗口 | 跳过表头后从 0 编号，`raw[11520:11616]`，2017-10-24 00:00 到 10-27 23:00 |
| 预测起点 | `t=11616`，首个未知时刻为 2017-10-28 00:00 |
| 重点追踪 | 未来第 6 小时，即 2017-10-28 05:00，取 `d[0,6,5]`。这时交换和冲击两条曲线都已展开 |
| 本次配置 | `wide=False`，`kind="real"`，`dyn=False`，`τ=64`，基础跨度 `h=336`，运行跨度 `H=720` |

### 一张图读懂每个维度

```text
过去 96 小时 × 7 个变量                  [1,96,7]
  │ 标准化、转置
  ▼
每个通道一条历史                         [1,7,96]
  ├─ 自身、邻居、分组、频谱、近期摘要     [1,7,254] ─┐
  ├─ 最近 1/4/12/24 小时的信息            [1,7,32]  ─┼─ 拼接 [1,7,294]
  └─ 可训练的通道身份                    [1,7,8]   ─┘         │
                                     线性层、通道混合、残差网络
                                                             ▼
                          z [1,7,128]   u [1,7,32]   level [1,7,1]
                               │             │                │
                               └─ 部分头使用 [1,7,160]         │
                                         │                    │
                96 个模式、8 个慢变化、6 对瞬态、2 个交换、相位   │
                                         ▼                    │
                        五条 [1,7,720] 相加得到 y              │
                                         └── d = level + s*y ─┘
                                                  [1,7,720]
```

第一个维度始终是一个样本，转置后第二维始终是七个通道。**第三维的含义换了三次**，从历史时刻变为特征，再变为系数或相位，最后才表示未来时刻。`[1,7,128]` 表示每个通道有一份 128 维摘要。模型没有保存 96 个各为 128 维的时间 token。

这里的 `96` 有三种用法，只有第一种表示历史长度。

- 读入 96 个过去时刻。
- `self.d(z)` 输出 96 个模式系数。数量由 `len(K)` 决定，见第 4 节。
- 如果只评估未来 96 步，取 `d[..., :96]`，形状为 `[1,7,96]`。交换后两轴再去批次维得到 `[96,7]`，仍需恢复单位。

## 2　从原始表到网络输入，逐个拆开 Scene.inputs

源码见 [stream.py 143–148](../evoworld_lean/engine/stream.py#L143-L148)、[experts.py 105–123](../evoworld_lean/engine/experts.py#L105-L123)、[runtime.py 127–143](../evoworld_lean/engine/base/runtime.py#L127-L143) 和 [world.py 27–73](../evoworld_lean/engine/base/world.py#L27-L73)。

### 2.1　先统一各列单位，再提取本窗口的形状

```python
X = (window - mu) / std                 # [1,96,7]，mu、std 各 [7]
a = X.transpose(1, 2)                   # [1,7,96]
b = (X @ G.T).transpose(1, 2)           # [1,7,96]
v, m = torch.var_mean(a, -1, correction=0, keepdim=True)
s = (v + 0.007).sqrt()                  # m、s 各 [1,7,1]
hist = (a - m) / s                      # [1,7,96]
```

上面是 ETTh1 路径的等价写法。独立复算时，`set_histories` 把单个窗口存成 `[96,7]`，给出的局部起点是 `[96]`。`lag=[-96,…,-1]`，所以 `ix` 的形状是 `[1,96]`，恰好取行 0 到 95。完整流里的起点为 `[11616]`，取到的仍是同一段。源码还会扣除周期表，ETTh1 的 `tab[1,7]` 与 `nt` 全零，所以 `r=a`、未来 `offset=0.0`。

**跟一下最后一笔油温。** 第一层标准化用训练段的统计量，让不同量纲的通道可以混合。第二层用本窗口自己的水平和波动，让网络主要看形状，同时保留 `m,s` 供以后恢复。

```text
油温最后一笔                    10.974000
全局标准化    (10.974000 - 17.128262) / 9.176491  ≈ -0.670655
96 小时均值 m                  -0.711607     （已在全局标准化坐标中）
窗口尺度 s = sqrt(var + 0.007)   0.194255
窗口内位置    (-0.670655 - m) / s                ≈ +0.210814
```

所以最后的油温低于训练段均值，同时略高于最近 96 小时均值。这两个符号可以相反。`0.007` 是手写的稳定项。源码在 `Scene.inputs` 里把 `hist` 也叫 `z`，下文特意换名，以免与 `observe` 生成的 128 维 `z` 混淆。

### 2.2　其他六个通道什么时候参与油温预测

第一次混合发生在 `X @ G.T`。`G[7,7]` 的每一行给出一个通道从其他通道读取的权重。OT 的一行近似为

```text
 HUFL     HULL     MUFL     MULL     LUFL     LULL     OT
 0.0569   0.4237   0.0444   0.2870   0.1016   0.0864   0
```

同一小时的七个全局标准化读数按这行加权，最后一个时刻的 OT 邻居值为 `0.339911`。对这条邻居历史单独计算局部均值和尺度，得到 `bn[1,7,96]`。这里使用训练数据统计出的固定关系。后面还会在隐藏层和预测头各混合一次。相关权重不能用来解释物理因果关系。

### 2.3　254 维究竟拼进了什么

| 在 `x` 中的切片 | 来源 | 末维 | 这一块保留的信息 |
| --- | --- | ---: | --- |
| `0:96` | `hist` | 96 | 自己的逐小时变化 |
| `96:192` | `0.5 * bn` | 96 | 邻居的逐小时变化 |
| `192:216` | `bn.unflatten(-1,(24,4)).mean(-1)` | 24 | 邻居每 4 小时的平均值，这一块没有乘 0.5 |
| `216:250` | `S` | 34 | 多个时间尺度的平滑值、振荡和能量 |
| `250:254` | `short` | 4 | 自己最近 1、4、12、24 小时的平均值 |

`short` 的计算先把 `hist` 折成 `[1,7,24,4]`，平均最后一轴得到 `[1,7,24]`。取原序列最后一点，加上最后 1、3、6 组的均值。本次 OT 为 `[0.210814, 0.487240, 1.092310, 0.720657]`。

`S` 的计算见 [features.py 20–43](../evoworld_lean/engine/base/features.py#L20-L43)。`hist @ bank` 用 `[96,33]` 得到 33 个读数，包含 8 个平滑值、12 个复数振荡的实部和虚部、1 个慢均值。`hist @ iv` 用 `[96,96]` 得到 96 个加权偏差，平方求和保留 1 维。拼成 34 维并截到 `[-5,5]`。这一步仍只看 96 个小时。

### 2.4　另外的 32 维 aux 在估计什么

想象只看前 92 小时和看全 96 小时，两种情况下未来误差会差多少。`aux` 提供的是此类差异的**估计特征**。推理时不需要拿到未来真值，也无需临时训练两个预测器。

[features.py 46–88、98–102](../evoworld_lean/engine/base/features.py#L46-L102) 实际执行以下变换。

```text
a.flatten(0,1)                           [7,96]        合并样本和通道
update_x(a, [1,4,12,24])                 [7,4,24]      4 个窗口，每个 24 项
转置                                      [4,7,24]
按窗口分别乘 W[4,24,8]                    [4,7,8]
转置、拆分                                [7,4,8] → [7,4,4,2]
恢复样本、通道并展平末三轴                [1,7,32]
```

这里从 `a` 重新标准化，方差稳定项为 `0.0001`。例如 `k=4` 时比较最后 4 小时和再前面 4 小时，计算均值、均值差、波动、乘积及非线性变换等 24 项。特征定义由人写，`W` 由训练段单独拟合。`4×4×2` 分别对应近期窗口、未来误差变化的时间基函数、均值偏差平方与去均值波动误差两类目标。它们是压缩系数，不能直接当成某个未来时刻的置信度。

最后还需要两项，`recent = 0.4 * a最后一点 + 0.6 * a最后四点均值`，`delta = recent - m`。本次 OT 的 `recent=-0.638437`，`delta=+0.073170`。这里取的是 `a` 的全局标准化坐标。

```python
# Scene.inputs 返回一个元组
x, aux, short, m, s, delta, offset = inp
# [1,7,254], [1,7,32], [1,7,4], 三个 [1,7,1], 标量 0.0
```

## 3　observe 怎样把历史编码成当前状态

对照 [world.py 90–132](../evoworld_lean/engine/base/world.py#L90-L132) 的层定义和 [166–178](../evoworld_lean/engine/base/world.py#L166-L178) 的调用。以下以 `net` 代替 `self`，用不同变量名区分被覆盖的中间值。推理时 Dropout 是恒等映射。

### 3.1　给七个通道共用同一套编码器

```python
q = (6 * aux).tanh()                                    # [1,7,32]
ids = net.id.expand(1, -1, -1)                          # [7,8] → [1,7,8]
enc = torch.cat([x, ids, q], dim=-1)                     # [1,7,294]
e0 = net.input(enc)                                     # [1,7,128]
e1 = e0 + 0.13 * net.msg(net.G @ e0)                     # [1,7,128]
z0 = net.norm(e1 + net.net(e1))                         # [1,7,128]
```

1. `254+8+32=294`。每一行代表一个通道。`id` 的七行是七个可训练的身份向量，使共用同一个网络的 OT 和 HUFL 能拥有不同身份。`6` 是定值。
2. `Linear(294,128)` 对七行逐行使用同一个 `weight[128,294]` 和 `bias[128]`。任取油温第一个输出，都是 294 个输入分别乘权重、求和再加偏置。此时 96 个历史位置已经混合到特征里了。
3. `G @ e0` 在通道轴上做 `[7,7] @ [1,7,128] → [1,7,128]`。`msg` 再用可训练的无偏置 `128→128` 线性层变换特征，乘固定的 `0.13` 加回自身。本次 OT 的第 0 维从 `1.375561` 变到 `1.446301`。
4. `net.net` 在最后一轴做 `LayerNorm → GELU → Dropout → Linear → GELU → Dropout → Linear`，两个线性层均为 `128→128`。保留残差，再做一次 LayerNorm。每一步形状都是 `[1,7,128]`。LayerNorm 在同一通道的 128 个特征上归一化，前面的 `m,s` 是沿着 96 个小时算的。

### 3.2　为什么有了 z0，还要再写入一次

```python
update = net.value(z0)                                   # [1,7,32]
u = q + 0.25 * update.tanh()                              # [1,7,32]
short32 = short.repeat_interleave(8, -1).clamp(-2, 2)     # [1,7,4] → [1,7,32]
z = z0 + 0.22 * net.write(u * short32)                    # [1,7,128]
```

每个时间窗口对应 8 个 `aux` 系数。`repeat_interleave` 把第一个短期读数连续复制 8 份，再复制第二个，依次往后，让每组系数乘到自己的近期读数。`value` 允许网络修正固定估计，`write` 再把这 32 维信息写回 128 维。

本例 OT 第一个系数，`aux₀=-0.005760`，所以 `q₀=tanh(6×aux₀)=-0.034547`。网络给出 `update₀=0.019739`，修正后 `u₀=-0.029613`。经过整个 `write` 矩阵后，`z₀` 向量的第一个坐标由 `2.679272` 变为 `2.630299`。这个坐标同时用到了 32 个输入，不能用第一个 `u` 单独算出。

### 3.3　先定一条基线，未来的各项变化再叠上去

```python
anchor = m + delta * net.lvl.sigmoid()  # [7,1] 广播到 [1,7,1]
level  = anchor + s * 0.32 * net.level(z)                # [1,7,1]
state  = torch.cat([z, u], -1)                           # [1,7,160]，在 forward 里拼
```

`lvl` 和 `level` 在源码中用途不同。`lvl` 是每个通道一个可训练数，经过 sigmoid 后决定从窗口均值向近期水平移动多少。`level` 这个线性层对本次 `z` 做 `128→1`，再给一个随输入变化的修正。

```text
OT 的 sigmoid(lvl) = 0.49776059
anchor = -0.71160680 + 0.07316977 × 0.49776059      ≈ -0.67518580
level  = -0.67518580 + 0.19425456 × 0.32 × 0.00286841 ≈ -0.67500752
恢复油温单位后的基线 = 17.12826157 + 9.17649078 × level ≈ 10.934061
```

到这里，**还没有生成任何一小时的预测**。`z` 是历史摘要，`u` 是近期信息的修正系数，`level` 给整条曲线定高度，`s` 定波动尺度。`state=[z,u]` 只送入 `storage` 和 `drift`。其他头会按需要单独使用 `z` 或 `u`。

## 4　forward 怎样生成未来 720 个点

看 [world.py 143–164](../evoworld_lean/engine/base/world.py#L143-L164) 的时间曲线表，再看 [222–240](../evoworld_lean/engine/base/world.py#L222-L240) 的矩阵乘法。为防止同名变量混淆，下文把 `forward` 里的 `a` 记作 `coef`。

**先看最简单的矩阵乘法。** 假如只有两条曲线，三列表示未来三个时刻。网络给系数 `[2,-1]`，曲线表两行分别是 `[1,1,1]` 和 `[1,0.5,0.25]`，乘出来就是 `[1,1.5,1.75]`。三点一起算出，后一个点无需读取前一个预测。真实第一项把这个例子的 2 行换成 96 行，3 列换成 720 列。

| 分支 | 网络根据本次窗口给出 | 按什么规则往未来展开 | 结果 |
| --- | --- | --- | --- |
| ① 模式 | 96 个带门控的系数 | 乘 `B[96,720]` | `[1,7,720]` |
| ② 慢变化 | 8 个系数 | 乘 `hold[8,720]` | `[1,7,720]` |
| ③ 衰减与冲击 | 各 6 个系数和 6 个门值 | 分别乘 `decays` 与 `delta`，均为 `[6,720]` | `[1,7,720]` |
| ④ 通道交换 | 每通道 2 个发送值和 2 个接收门 | 跨通道投影，再乘 `exchange[2,720]` | `[1,7,720]` |
| ⑤ 相位 | 48 个初值与运动控制量 | 60 次 12 小时相位更新和块内读出 | `[1,7,720]` |

### 4.1　第一项 96 个系数如何变成曲线

```python
coef = net.d(z) * (1 + 0.75 * net.storage(state).tanh())
mode = coef @ net.B
# net.d      [1,7,128] → [1,7,96]
# storage    [1,7,160] → [1,7,96]
# mode       [1,7,96] @ [96,720] → [1,7,720]
```

`net.d` 决定系数的符号和大小，`storage` 输出经变换后给出约 `0.25~1.75` 倍的缩放。它对一条预测的每个模式给一个倍率，**不会在每个未来小时重新算倍率**。本次 OT 的第 0 个系数为 `-0.02818888 × 0.98430526 = -0.02774646`。

未来第 6 小时就是取时间表的第 5 列，与所有系数做点积。

```python
mode[0,6,5] = (coef[0,6,:] * net.B[:,5]).sum()    # 约 -0.33056247
# 第 0 项是 -0.02774646 × 0.19318350，另有 95 项
```

**矩阵里为什么有时间演化？** [powers](../evoworld_lean/engine/base/world.py#L10-L24) 给每个模式一个初始幅度 `α`、衰减率 `ρ` 和每步转角 `θ`。每步把当前复数状态乘上 `ρ·exp(iθ)`。第 `j` 列可以直接写成 `α ρ^j cos(jθ)` 和 `α ρ^j sin(jθ)`。代码用闭式一次算出全部列。例如初值 0.8、每步乘 `exp(-1)`、转角 0 的模式，前三项约为 `0.8, 0.2943, 0.1083`。

- ETTh1 的 `P` 有 53 个三元组，10 个零转角、43 个非零转角。取全部 53 个实部，再取 43 个非零转角对应的虚部，得到 96 列。这解释了第二个 96。
- `powers(P,720)` 是 `[720,96]`，`K[96,96]` 对不同方向作缩放与混合。`B = K @ powers(...).T` 是 `[96,720]`。因此 `B` 的某一行通常已混合多个原始模式。
- [Base.resize](../evoworld_lean/engine/base/backbone.py#L78-L81) 调用 [stabilize](../evoworld_lean/engine/base/world.py#L254-L268)。前 336 列保持原值，第 337 小时起，用前两个 24 小时周期的对应列按 `0.75/0.25` 加权作为锚点，再按偏离幅度收缩，半径参数为 `0.22`。这个保护直接作用于 `B`。本例第 6 小时不受它影响。

### 4.2　第二项给不同持续时间的偏移

```python
slow = net.drive(z) * net.drift(state).tanh()       # 两个输出均 [1,7,8]
term2 = 0.22 * (slow @ net.hold)                     # [1,7,720]
```

`hold[i,j] = exp(-j/Tᵢ)`，其中 `T=[0.75,2,6,14,64,192,256,1200]` 小时。较短的项很快消失，较长的项能把偏移延续到很远。`drive` 和 `drift` 学习当前窗口要用哪些系数。这组时间尺度含短项和长项，“慢变化”只说明设计目的。

### 4.3　第三项区分立刻生效的变化和延迟出现的冲击

```python
g = (net.feedback(z) + net.value_gate(u)).sigmoid()       # [1,7,6]
speed, jump = net.motion(z).chunk(2,-1)                    # [1,7,12] → 两个 [1,7,6]
term3 = 0.38 * ((speed*g) @ net.decays + (jump*(1-g)) @ net.delta)
```

六个时间尺度为 `[1,4,16,64,256,144]` 小时。令 `D=exp(-j/T)`，前一路乘 `D`，后一路乘 `(1-D)D`。第一小时 `j=0` 时前者为 1，后者为 0。第 6 小时若 `T=16`，两者为 `0.731616` 和 `0.196354`。模型给这个尺度的 `g=0.667332`。这就是在同一张曲线表上，根据输入调节两种时间形状的比例。

注意 `net.delta[6,720]` 是冲击曲线表，`inp` 的 `delta[1,7,1]` 是近期均值与窗口均值之差。两个变量只是同名。这里的 `feedback` 是一个线性层，本次没有输入未来误差。

### 4.4　第四项让通道在预测时共享变化

```python
v = net.send(z)                                           # [1,7,2]
gate = net.receive(z).sigmoid() * (0.5 + g[..., :2])       # [1,7,2]
pooled = net.U.T @ v                                      # [2,7] @ [1,7,2] → [1,2,2]
shared = (net.U @ pooled) * gate                          # [7,2] @ [1,2,2] → [1,7,2]
term4 = 0.23 * (shared @ net.exchange)                    # [1,7,720]
```

`U` 在通道维上把七个通道投影到两个公共方向，再投回七个通道。`pooled` 中两个 2 含义不同，一个是公共方向，一个是每个通道发送的两个特征。`U` 固定，发送和接收随窗口变化。

时间表的每一行是慢指数减快指数，两个时间常数对为 `(0.5,6)`、`(64/3,192)`。因此第一小时两行都是零。本次 OT 第 6 小时可以把整个分支手算完。

```text
0.23 × (0.08078508 × 0.43455282 + 0.13046351 × 0.18322939)
≈ +0.01357233
```

## 5　第五项 rotate 到底在递推什么

这一段最适合先读 [world.py 180–198](../evoworld_lean/engine/base/world.py#L180-L198) 的串行版本，再看 [199–220](../evoworld_lean/engine/base/world.py#L199-L220) 的并行实现。前面四张表沿着每小时的 `j=0,…,719` 展开。这里的时钟是 **12 小时一块**，读出第一个块之前先更新一次。

### 5.1　网络从当前历史生成起点和运动参数

```python
Q = net.turn(z).view(1,7,8,6).tanh()     # [1,7,128] → [1,7,48] → [1,7,8,6]
```

每通道有 6 组并行的振荡器，每组 8 个数。下面每个小写或大写变量的形状都是 `[1,7,6]`。这里的 `B` 是相位增量，和前面的 `net.B` 矩阵无关。

| `Q` 的行 | 如何转换 | 这个量做什么 |
| --- | --- | --- |
| `0:3` | `a,b,c = π × Q` | 三层相位的起点 |
| `3:6` | `A,B,C = omega + 0.035 × Q` | 每 12 小时的相位增量 |
| 第 6 行 | `k = 0.20 + 0.13 × Q` | 第一层影响第二层的强度 |
| 第 7 行 | `r = 0.29 + 0.18 × Q` | 前两层影响第三层的强度 |

`omega[3,6] = 2π × 12 / periods`，周期表由人指定。例如第 1 组第一层的基础周期为 1008 小时，基础相位增量约为 `0.07480` 弧度。结合这一次窗口的 `turn` 输出后，实际增量为 `0.08469453`。这些增量与耦合强度对本轮预测固定，变化的是各块的相位。

### 5.2　每走一步，先更新 a，再用新的 a 更新 b，最后更新 c

```python
for block in range(60):
    a = a + A
    b = b + B + k * torch.tanh(1.5 * a.sin())
    c = c + C + r * torch.tanh(b.sin() + 0.5 * a.cos())
    phases.append(torch.cat([a,b,c], -1))    # [1,7,18]
```

只抽取 OT 第 1 组振荡器。以下数值均按弧度计算，显示值有舍入。

```text
a₁ = -0.842816 + 0.084695
   ≈ -0.758121
b₁ = 1.123573 + 0.229928 + 0.121900 × tanh(1.5 × sin(a₁))
   ≈ 1.259097
c₁ = 2.723452 + 3.162014 + 0.280869 × tanh(sin(b₁) + 0.5 × cos(a₁))
   ≈ 6.128560
```

第 2 块以这三个更新后的值作为起点，固定增量和耦合强度继续用。这里确实有状态转移。到第 13 小时，模型用第 2 块的相位，过程中没有读第 12 小时的真实油温或预测油温。

默认实现可以并行，因为依赖只沿 `a → b → c` 的方向传递。先算所有 `aₙ = a₀ + nA`，再把每块对 `b` 的增量用 `cumsum` 累加，有了所有 `bₙ` 后，同样计算所有 `cₙ`。这里 `n=1,…,60`。实测串行与并行的整条 `rotate` 最大绝对差为 `2.02×10⁻⁶`，属于本次浮点运算顺序变化的量级。

### 5.3　每个块的 18 个相位怎样读成 12 个数

```text
60 块 × 每块 3 层 × 6 组相位               [1,7,60,18]
分别取 cos 和 sin，再沿末维拼接            [1,7,60,36]
pulse 线性读出 36→14，再过 tanh             [1,7,60,14]
其中 12 个波形值 + 1 个跨块值 + 1 个幅度值
每块得到 12 个小时                         [1,7,60,12] → [1,7,720]
```

令 `w` 是本块 14 维输出，`w_prev` 是上一块输出。第一块的上一块用初始相位算。第 6 小时在第 1 块内取下标 5。

```text
相位项 = (0.14 + 0.06 × w[13]) × (w[5] - mean(w[:12]))
       + 0.12 × (w[12] - w_prev[12])
       = (0.14 + 0.06 × 0.09929042) × (0.01099312 - (-0.01323346))
       + 0.12 × (-0.05516274)
       ≈ -0.00308348
```

前一部分只改变块内形状，因为减去了这 12 个数的均值。后一部分给整块相同的偏移。要研究耦合机制，可以用 `rotate(z, off=True)` 把 `k,r` 置零。此时独立振荡仍在运行。若要去掉整条相位分支，应在相同的 `z` 和其余四项下，减去整条 `rotate(z)`。

## 6　把所有分支加回同一个油温预测

[world.py 233–245](../evoworld_lean/engine/base/world.py#L233-L245) 先加五条曲线，随后用 `[1,7,1]` 的 `level` 和 `s` 沿时间自动广播。最后再用第 2 节的全局统计量恢复单位。**不要重复加一次 `m`**，它已经进入 `level`。

```python
y = mode + term2 + term3 + term4 + rot            # [1,7,720]
d = level + offset + s * y                        # [1,7,720]，仍是全局标准化值
raw_D = d.transpose(1,2) * std + mu               # [1,720,7]，为理解而单独还原
ot_at_hour_6 = raw_D[0,5,6]                       # 等价于 d[0,6,5]*std[6]+mu[6]
```

| 2017-10-28 05:00 的油温 | 加入 `y` 的数，已含各自倍率 | 恢复油温单位后的增量 |
| --- | ---: | ---: |
| ① 模式 | −0.33056247 | −0.58925247 |
| ② 慢变化 | −0.09251094 | −0.16490771 |
| ③ 衰减与冲击 | −0.02673814 | −0.04766275 |
| ④ 通道交换 | +0.01357233 | +0.02419370 |
| ⑤ 相位 | −0.00308348 | −0.00549653 |
| 合计 | **−0.43932268** | **约 −0.783126** |

```text
d[0,6,5] = -0.67500752 + 0 + 0.19425456 × (-0.43932268)
         ≈ -0.76034796
油温预测 = 17.12826157 + 9.17649078 × (-0.76034796)
         ≈ 10.150936
```

也可以从油温基线 `10.934061` 出发，加上表中最右列。末位差异来自舍入。改变 `j` 就在同一批系数下读不同列，D 的第 1、6、96 小时分别是 `11.235095、10.150936、10.544310`。这三个数来自同一次前向计算。

**此处有两个不同的问题。** 该时刻哪一项在数值上贡献最多？本例为第一项。去掉哪一项会让整个数据集误差变大？单点无法回答，需要在相同预测起点和预测跨度上做消融。

### 为什么你调用 start 会看到另一个数

同一个起点、同一个第 6 小时、同一列 OT，全部换回油温单位。

| 观察位置 | 数值 | 读法 |
| --- | ---: | --- |
| `net(inp, compare=True)[0]` | 10.293341 | C 对照头，共用编码器，直接用 `self.c(z) @ B` 加上基线与尺度 |
| `net(inp)` 或 `net(inp, compare=True)[1]` | **10.150936** | 本文逐步复算的 D |
| `base.outputs(idx)[0]` | 10.193428 | D 再加 Duration 修正，ETTh1 的 `rule` 为空，传播函数直接返回 |
| `EvoWorldLean("ETTh1").start(raw[:11616])[5,6]` | 10.516125 | 完整服务在这个起点冷启动的最终输出，包含候选、校正和外层融合 |

C 和 D 在这里共享一次编码，平行读出。`compare=True` 第三个返回值是 `update` 对 `q` 的 Smooth L1 标量损失，默认推理不使用。`backbone.core` 把 D 临时命名为 `r`，随后才算 Duration。完整系统还用到了另一些同类网络，部分路径会替换 D。表中各行不能解释成依次相加的四项。

我在完整 `start` 过程中给 `base.net` 加了只读 hook。首次截获的 D 与独立 96 行示例在 `7×720` 个位置上的最大绝对差为 0。这验证了本文的入口。完整服务本身仍要求按起始行对齐的历史，冷启动和已经逐小时运行的服务也可能给出不同结果。

代码边界可跟到 [backbone.py 34–42、83–87](../evoworld_lean/engine/base/backbone.py#L34-L87)、[propagation.py 196–198](../evoworld_lean/engine/base/propagation.py#L196-L198)、[fusion.py 74–108](../evoworld_lean/engine/fusion.py#L74-L108)、[model.py 85–102](../evoworld_lean/model.py#L85-L102)。

## 7　哪些是学出来的，哪些由人设计

判断时分开问两件事。这个数有没有从训练数据估出来？这个数是不是 `WorldModel` 的可训练参数？这两个问题的答案可能不同。

| 来源 | 具体对象 | 换一个窗口会怎样 | 改动时应注意 |
| --- | --- | --- | --- |
| 主干训练得到的参数 | `id、lvl`，所有 Linear 的权重和偏置，LayerNorm 的缩放与偏置 | 参数固定，层的输出随窗口变 | 改输入维度或头的维度通常会使旧权重不匹配 |
| 用训练数据统计或单独拟合 | `mu、std、G、U`、8 个 Welch 频点、`W、τ` | 在当前数据集上固定 | 迁移数据集时要重新估计，避免使用测试段 |
| 人设定规则后算出的表 | `P、K、B、hold、decays、delta、exchange、omega、time、bank、iv` | 同配置同跨度下固定，部分表还依赖上一行的统计结果 | 改预测长度会重建相应的时间表，改时间常数会改变曲线的含义 |
| 人写的计算结构和常数 | 96 步、1/4/12/24 组、128 维、12 小时块、耦合方程、`0.13/0.22/0.38/0.23` 等 | 由代码指定 | 即使权重还能加载，改倍率也会改变原来的分布 |
| 由当前窗口计算的值 | `m、s、short、aux、q、z、u、level、coef、g` 与相位 | 每次预测都可能变 | 看数值要先对齐窗口。这些值没有作为独立参数存进权重 |

### 7.1　如何从 PyTorch 代码确认

[backbone.py 45–64](../evoworld_lean/engine/base/backbone.py#L45-L64) 从权重包读取场景张量，建立 `WorldModel`，严格载入 `p["net"]`，最后调用 `eval()`。主干来自 [experts.py 37–42](../evoworld_lean/engine/experts.py#L37-L42) 激活的 `weights/EvoWorld.pt`。`weights/ETTh1.pt` 还提供全局统计量和另外的网络。

- `nn.Parameter`、`nn.Linear`、`nn.LayerNorm` 的可训练参数出现在 `named_parameters()`。构造器中某些层的零初始化在载入训练权重后会被覆盖。
- `omega、time` 用 `register_buffer` 登记。`G、U、K` 等也可以只是普通张量属性，`W` 挂在 `Scene` 上。仅凭某个量存在权重文件里，不能判定它参加了主干反传。
- 实测当前 `base.net` 注册 **148,366** 个参数。沿 `net(inp).sum()` 查询计算图，只有 `c.weight、c.bias` 不连到 D，合计 `128×96+96=12,384` 个。因此 **135,982** 个参数位于 D 计算路径上。这个数不包含外部系统，也不证明每个参数在某个训练批次都得到了非零更新。`eval()` 控制 Dropout 等层的行为，是否计算梯度另由 PyTorch 上下文控制。

### 7.2　固定量又是哪里来的

下面区分正式推理和历史训练资料。正式代码加载这些值。来源依据是相邻的历史脚本和数值核对，没有重训整个系统。

| 对象 | 构造方法与核对结果 |
| --- | --- |
| `mu,std` | ETTh1 前 8640 行按列求均值和总体标准差，可复现本例的 OT 统计量 |
| `G,U` | 前 8640 行求通道相关系数，对角置 −1，每行选 6 个邻居，对 5 倍相关系数做 softmax。`U` 取 `G+Gᵀ` 最大两个特征值对应的特征向量。重算 `G` 最大差约 `2.38×10⁻⁷`，`UUᵀ` 约 `1.34×10⁻⁷` |
| `spec34` 的频率 | 训练段标准化后用长度 2048 的 Welch 谱，跨通道平均取强度最高的 8 个局部峰，可复现权重内 `[85,1,171,4,7,10,12,256]/2048`。原始选峰脚本未定位。另 4 个频率 `1/8,1/16,1/48,1/128` 由代码指定。它们用于输入特征 |
| `W,τ` | 历史脚本按时间分三折，用更早的窗口拟合岭回归教师。在后段分别比较完整输入与删去最近 1、4、12、24 点的误差，把误差改善量拟合到 24 个特征上，再沿时间压缩。`τ` 从 `3,8,16,32,64,128,256` 中按投影误差选出 64。正式 `W` 与历史 `ETTh1_336.pt` 的 `real.W` 逐元素相同 |
| `P,K` | `P` 取固定衰减、日周期、周谐波等模式，并用 `τ` 构造部分衰减率。`K` 用这些模式在 336 步上的 Gram 矩阵做特征分解和尺度调整。重算 `P` 一致，`K` 最大差约 `1.16×10⁻¹⁰`。输入的 Welch 峰没有直接填进 ETTh1 的 `P` |

历史证据在服务器相邻目录 [model.py 10–95](../../EvoWorld-history/说明/研究证据/model.py#L10-L95)、[value.py 47–108](../../EvoWorld-history/说明/研究证据/value.py#L47-L108) 和 [ETTh1_336.json](../../EvoWorld-history/rollout_all9_20261222/assets/ETTh1_336.json)。本地只复制讲义时，点源码链接需要在服务器仓库内打开这份文件。

## 8　这和世界模型、直接多步预测有什么关系

可以按三个计算问题来描述自己的工作。

1. **我从过去估计了什么？** 每通道一份 `z`，近期信息 `u`，水平 `level`，以及由它们生成的模式系数、相位初值、运动增量与耦合强度。
2. **拿掉未来观测后，哪些量还会变化？** 衰减和振荡模式随预测距离变化，时间表可看作某些递推的预计算结果。`rotate` 的 18 个相位按块更新。`z,u` 自身在这一次预测内保持固定。
3. **我怎样把状态变成观测？** 固定时间表和可学习的读出层生成五项变化，再用水平和尺度恢复每小时的值。预测没有动作输入，也没有显式模拟某项干预后的世界。

因此最准确的称呼是**带结构化状态推演的多变量时序预测主干**。它和世界模型共享“从观测估计状态、无新观测时向前演化、再读出观测”的思路。代码体现了人指定的转移规律与网络预测的初值、系数及部分动力学参数。仅凭这个结构，无法证明学到了可干预的物理规律。

对照最简单的直接多步头 `Linear(128,720)`，其每个未来位置可以有独立的一行权重。这里第一项用 `96` 个随输入变化的系数和共享时间表约束整条曲线，其余各项再补充不同形状。对照本项目的 C 头时，**C 也使用 `B`**，D 在其上增加了系数门控、慢变化、瞬态、交换和相位，并使用自己的一套系数头。比较 C 与 D 只能说明两整套读出的差异，不能单独归因给 `rotate`。

一个很好的自检是把预测长度设为 96。实测同一权重、同一窗口下，`B` 变为 `[96,96]`，相位走 8 块，`d` 为 `[1,7,96]`，与 720 步运行的前 96 步最大差为 0。输入编码器完全没动。反过来，如果把历史长度改成 192，`254` 的拼法、`bank/iv` 和线性层输入维度都需要一起考虑。

## 9　在服务器上复算

下面的命令从本 Markdown 末尾抽出完整 Python 段执行。它只读数据与现有权重，不运行优化器。主体只读取 96 行，末尾独立核对 `start` 才读取从第 0 行到 `t-1` 的全前缀。可在各个 `check` 后加断点。若只关心主干，可在 `# Optional` 之前停下。

```bash
cd '/root/data3/huangchanni/moe/ts_restart/时序系统调研/EvoWorld-20261224'
sed -n '/^# TRACE_BEGIN$/,/^# TRACE_END$/p' '架构学习/ETTh1_WorldModel逐层推演.md' | \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/data1/anaconda3/bin/python -B -
```

对照输出时先找 `5 terms`、`wave, d, raw OT`、`max abs errors` 和 `unused in D`。数字以本次 CPU 实测为准，不同设备或底层数学库可能有小幅舍入差异。

```python
# TRACE_BEGIN
import numpy as np
import torch
from evoworld_lean import EvoWorldLean
from evoworld_lean.engine.base.features import update_x, response
from evoworld_lean.engine.base.world import powers

torch.set_num_threads(1)
torch.set_grad_enabled(False)
t, H = 11616, 720
raw = np.loadtxt("data/ETTh1.csv", delimiter=",", skiprows=1+t-96,
                 usecols=range(1, 8), max_rows=96, dtype=np.float32)
model = EvoWorldLean("ETTh1")
ex = model._engine.experts
rt = ex.api.runtime
base = rt.base
scene, net = base.d, base.net
mu, std = ex.p["mu"], ex.p["std"]
window = torch.from_numpy(raw)[None]
X = (window - mu) / std
idx = rt.set_histories(X)
inp = scene.inputs(idx, H)
ot, j = 6, 5
def show(label, *vals):
    print(label, " ".join(f"{float(x):.8f}" for x in vals))
def check(a,b):
    torch.testing.assert_close(a, b, atol=5e-6, rtol=1e-5)

# Scene.inputs, ETTh1 only
assert not net.wide and net.kind == "real" and not net.training
x, aux, short, m, s, delta, offset = inp
assert offset == 0.0 and scene.tab.abs().max().item() == 0
a = X.transpose(1,2).contiguous()
b = (X @ net.G.T).transpose(1,2).contiguous()
def local(v):
    var, avg = torch.var_mean(v, -1, correction=0, keepdim=True)
    scale = (var + 0.007).sqrt()
    return (v-avg)/scale, avg, scale
hist, avg, scale = local(a)
bn = local(b)[0]
check(m, avg)
check(s, scale)
spec = torch.cat([hist @ scene.bank, (hist @ scene.iv).square().sum(-1,True)],-1).clamp(-5,5)
pool = lambda h: h.unflatten(-1, (24,4)).mean(-1)
sh = torch.cat([hist[..., -k:].mean(-1,True) for k in (1,4,12,24)], -1)
recent = 0.4*a[..., -1:] + 0.6*a[..., -4:].mean(-1,True)
check(short, sh)
check(delta, recent-m)
check(x, torch.cat([hist, 0.5*bn, pool(bn), spec, sh], -1))
F = update_x(a.flatten(0,1), scene.ks)
check(aux, response(F, scene.W).reshape(1,7,32))
show("OT raw, mu, std, X, neighbor", window[0,-1,ot],mu[ot],std[ot],a[0,ot,-1],b[0,ot,-1])
show("m, s, recent, delta", *[v[0,ot,0] for v in (m,s,recent,delta)])
show("short", *short[0,ot])
show("aux[:4]", *aux[0,ot,:4])

# WorldModel.observe
q = (6*aux).tanh()
enc = torch.cat([x,net.id.expand(len(x),-1,-1),q], -1)
e = net.input(enc)
e = e + 0.13*net.msg(net.G @ e)
z0 = net.norm(e + net.net(e))
u = q + 0.25*net.value(z0).tanh()
z = z0 + 0.22*net.write(u*short.repeat_interleave(8,-1).clamp(-2,2))
anchor = m + delta*net.lvl.sigmoid()
level = anchor + 0.32*s*net.level(z)
obs = net.observe(inp)
for y0,y1 in zip((z,level,s,offset,net.value(z0),u),obs):
    check(y0,y1)
show("q[0], update[0], u[0], z0[0], z[0]", *[v[0,ot,0] for v in (q,obs[4],u,z0,z)])
show("sigmoid(lvl), anchor, level_head, level", net.lvl[ot,0].sigmoid(),anchor[0,ot,0],net.level(z)[0,ot,0],level[0,ot,0])

# WorldModel.forward
state = torch.cat([z,u],-1)
coef = net.d(z)*(1+0.75*net.storage(state).tanh())
slow = net.drive(z)*net.drift(state).tanh()
g = (net.feedback(z)+net.value_gate(u)).sigmoid()
speed,jump = net.motion(z).chunk(2,-1)
v = net.send(z)
gate = net.receive(z).sigmoid()*(0.5+g[...,:2])
shared = (net.U @ (net.U.T @ v))*gate
rot = net.rotate(z)
parts = [coef @ net.B, 0.22*(slow @ net.hold),
         0.38*((speed*g) @ net.decays + (jump*(1-g)) @ net.delta),
         0.23*(shared @ net.exchange), rot]
wave = sum(parts)
d = level + offset + s*wave
c_ref, d_ref, loss = net(inp,compare=True)
check(d,d_ref)
check(d,net(inp))
check(rot,net.rotate(z,serial=True))
B0 = (net.K.double() @ powers(net.P,H,net.K.device).T).float()
check(net.B[:,:336],B0[:,:336])
for name in ("a","hist","spec","F","x","aux","enc","z","u","state","coef","slow","g","shared","rot","d"):
    print(name,tuple(globals()[name].shape))
show("coef0 before, multiplier, coef0, B[0,j]",net.d(z)[0,ot,0],1+0.75*net.storage(state)[0,ot,0].tanh(),coef[0,ot,0],net.B[0,j])
show("5 terms",*[v[0,ot,j] for v in parts])
show("5 terms raw",*[v[0,ot,j]*s[0,ot,0]*std[ot] for v in parts])
show("raw baseline",level[0,ot,0]*std[ot]+mu[ot])
show("wave, d, raw OT",wave[0,ot,j],d[0,ot,j],d[0,ot,j]*std[ot]+mu[ot])
show("max abs errors: d, rotate",(d-d_ref).abs().max(),(rot-net.rotate(z,serial=True)).abs().max())

# WorldModel.rotate, first 12 hours
Q = net.turn(z).view(1,7,8,6).tanh()
a0,b0,c0 = (torch.pi*Q[...,:3,:]).unbind(-2)
A,B,C = (net.omega + 0.035*Q[...,3:6,:]).unbind(-2)
k,r = 0.20 + 0.13*Q[...,6,:], 0.29 + 0.18*Q[...,7,:]
a1 = a0 + A
b1 = b0 + B + k*(1.5*a1.sin()).tanh()
c1 = c0 + C + r*(b1.sin()+0.5*a1.cos()).tanh()
def pulse(*phases):
    t = torch.cat(phases,-1)
    return net.pulse(torch.cat([t.cos(),t.sin()],-1)).tanh()
w0,w1 = pulse(a0,b0,c0),pulse(a1,b1,c1)
diff = w1[...,12:13]-w0[...,12:13]
block = (0.14+0.06*w1[...,13:])*(w1[...,:12]-w1[...,:12].mean(-1,True))+0.12*diff
check(block,rot[...,:12])
show("a0,A,a1,b0,B,k,b1,c0,C,r,c1",*[t[0,ot,0] for t in (a0,A,a1,b0,B,k,b1,c0,C,r,c1)])
show("w1[j], mean, w1[13], diff, rot",w1[0,ot,j],w1[0,ot,:12].mean(),w1[0,ot,13],diff[0,ot,0],block[0,ot,j])

# Which parameters are on the D computation graph?
params = dict(net.named_parameters())
print("registered parameters", sum(p.numel() for p in params.values()))
with torch.enable_grad():
    grad = torch.autograd.grad(net(inp).sum(),tuple(params.values()),allow_unused=True)
print("unused in D", [n for n,g0 in zip(params,grad) if g0 is None])
print("parameters on D path",sum(p.numel() for p,g0 in zip(params.values(),grad) if g0 is not None))
def raw_ot(pred):
    return pred[0,ot,j]*std[ot]+mu[ot]
show("C, D, Base (raw OT)",raw_ot(c_ref),raw_ot(d_ref),raw_ot(base.outputs(idx)[0]))
show("D, steps 1 and 96",*[d[0,ot,ji]*std[ot]+mu[ot] for ji in [0,95]])
# Optional independent full-service cross-check. Read only rows before t.
data = np.loadtxt("data/ETTh1.csv",delimiter=",",skiprows=1,
                  usecols=range(1,8),max_rows=t,dtype=np.float32)
captured = []
def hook(module, args, output):
    pred = output[1] if isinstance(output,tuple) else output
    captured.append(pred.clone())
handle = net.register_forward_hook(hook)
try:
    final = model.start(data)
finally:
    handle.remove()
check(captured[0],d)
show("max diff with first hooked D, cold Lean OT", (captured[0]-d).abs().max(),final[j,ot])

# Compare the same D computed directly for H=96 (in this process only).
idx = rt.set_histories(X)
base.resize(96)
d96 = net(scene.inputs(idx,96))
check(d96,d[...,:96])
print("H=96",tuple(net.B.shape),tuple(net.time.shape),tuple(d96.shape))
show("max diff with 720 prefix", (d96-d[...,:96]).abs().max())
# TRACE_END
```
