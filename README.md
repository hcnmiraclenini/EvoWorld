# EvoWorld

**让状态模型先推演，再用已经兑现的历史误差判断，旧经验的平均水平和起伏形状各能信多少。**

[17 页架构与实证报告](reports/report.pdf) · [网页版](reports/report.html) · [交互查表](reports/explore.html) · [逐长度明细](reports/comparison.csv) · [来源](SOURCES.md)

[综合汇报](汇报_20261225/EvoWorld综合汇报.md) · [架构学习笔记](架构学习/README.md) · [三套冻结模型复现](reproduction/README.md)

克隆后先安装 Git LFS，再执行 `git lfs pull`。权重文件通过 LFS 保存。原始数据 `data/` 未纳入 Git，需按下文自备。

![状态推演、历史参照、分量融合与到期反馈](reports/figures/architecture.png)

## 统一世界模型入口

本独立仓库把冻结的底层数值路径整理成一个统一的世界状态接口，公开模型名为 **EvoWorld**。状态对象同时记录最近 96 步真实观测、`t-97` 以前的长期历史记忆、候选轨迹、已经到期的水平和波形反馈、当前选择结果以及最终预测。入口位于 [evoworld_lean/world_state.py](evoworld_lean/world_state.py)，根目录的 [world_model.py](world_model.py) 只是同一实现的兼容导出。

这次重构没有另造一套权重，也没有改动正式模型。`start`、`update` 和 `reset` 委托同一个冻结的 `EvoWorldLean`，合约测试验证了 `start/update` 输出与冻结数值路径逐字节一致。完整数学架构和因果边界见 [统一世界模型报告](reports/world_model_report.md)，也可打开 [网页版报告](reports/world_model_report.html)。

| 九任务等权平均 | MSE | MAE | 12 步水平 | 12 步波形 |
|---|---:|---:|---:|---:|
| **EvoWorld** | **0.246611** | **0.283814** | **0.159810** | **0.086801** |

仓库内的合约测试还检查了未来扰动因果性、最近窗口长度、长期历史截止点和逐步预测哈希。运行 `python -B -m unittest discover -s tests -v` 可复核。

## 保留的版本

本目录是独立的冻结推理仓库，不依赖正式项目导入。默认只有一套轨迹选择规则，完整模型仍保留不同种子的预测、多个候选和三类历史参照。允许在真实值到达后改变可信度。输入包括最近 96 步及更早的真实历史。线上不给预测值充当真实观测。

| 九任务等权平均 | MSE | MAE | 12 步水平 | 12 步波形 |
|---|---:|---:|---:|---:|
| 原双策略综合版 | 0.247063 | 0.284008 | 0.160262 | 0.086801 |
| **当前 EvoWorld** | **0.246611** | **0.283814** | **0.159810** | **0.086801** |
| 单策略均值优先 | 0.246438 | 0.283692 | 0.159640 | 0.086798 |
| 四项均值不退下 MSE 最低的双策略 | 0.246332 | 0.283606 | 0.159543 | 0.086789 |

1. 每个数据集内对可用预测长度等权求平均，再均分九个数据集。误差在训练段标准化尺度计算。12 步水平误差与块内波形误差之和为 MSE，MAE 单独计分。
2. 在 132 条历史记录中，按旧方案四项均值不升、任一任务各项增幅不超过 0.25%、任一任务单个长度各项增幅不超过 0.5% 的条件筛选，当前版是符合条件的单策略里 MSE 最低者。这是工程筛选条件。即使均值下降，ETTh1、PEMS03 的 MSE 和 MAE 也略升。单策略均值优先版在 PEMS03 的水平误差升 0.386%。[原始表](evidence/ablation/all.csv) · [版本核对](reports/record_check.csv)
3. EvoWorld 对 CARNet 论文公布值按任务双胜 8/9，对 TStruct 3/7，对收录论文逐项取最低值双胜 4/9，按预测长度为 13/30。不同论文的可见信息与起点有差异。这里没有证明在统一协议下超越所有最新模型。与四个重新拟合的共享线性对照比较，四组都是 9/9 任务平均双胜。
4. 旧测试窗口已参与开发。全量成绩来自之前冻结预测的完整回放。本次在九个原始数据集逐条抽查 376 个起点，重构前后的预测哈希全部相同。另有流式和原批量计算之间的 PEMS08 临界差异，详见报告第 16 页。所有全量数字均保留其原始评估方式。

## 怎么学，怎么预测

训练时，最近 96 步形成推演状态，旧历史经过可学习滤波器。零初始残差读出和推演轨迹相加，误差同时更新这条推演路径和记忆。训练用 FFT，在验证段选轮，预测时按真实观测递推。教师、校准、历史回归和最终融合分阶段构建。训练范围、损失权重和选轮见报告第 6 页及 [原训练协议](evidence/joint_protocol.md)。这里只提供冻结推理和评估链，未包含早期完整重训链。

部署时，先生成和校准候选，统一规则选择主轨迹。三种历史参照共用季节分解，将各自想加给主预测的修正分成每 12 步的均值和去均值起伏。分别从已经到期的真实误差估计权重，所以可以借用去年的高峰时刻，同时不照搬去年的负荷高度。尚无证据时外层修正为零。

| 实现入口 | 责任 |
|---|---|
| [model.py](evoworld_lean/model.py) | 启动、接收真实行、组装并输出轨迹 |
| [world.py](evoworld_lean/engine/base/world.py) · [iir.py](evoworld_lean/engine/iir.py) | 近期状态推演、旧历史递推 |
| [stream.py](evoworld_lean/engine/stream.py) · [selector.py](evoworld_lean/engine/selector.py) | 校准、等待目标到齐、整条选择 |
| [history.py](evoworld_lean/history.py) | 多尺度、周期、低秩分块历史参照 |
| [geometry.py](evoworld_lean/geometry.py) · [feedback.py](evoworld_lean/feedback.py) | 分量投影、已到期的块级更新与受限修正 |

## 冻结结果与安装复核

在仓库根目录执行。依赖见 requirements.txt。建议在独立 Python 环境执行。

```sh
python -m pip install -e .
python -m pip install -r requirements.txt
python -B -m evoworld_lean verify
python -B -m unittest discover -s tests -v
python -B tools/compare.py
python -B tools/check_records.py
python -B tools/report.py
python -B tools/explore.py
```

这会核对 28 份权重、时间边界和 191,596 个已封存起点与长度指标，生成报告 HTML、SVG、交互查表与 CSV。它重建的是已有结果表，不会从指标文件恢复原始观测并重新完成九任务全量推理。PDF 和 PNG 已随包提供。打印 PDF 使用 A4、无额外页边距、关闭页眉页脚、开启背景。若安装 Node，可运行 `node tools/test_explore.cjs`。研究包已有归档，脚本重建输出时请用工作副本。

ICML 投稿前审计见 [ICML 2027 投稿前审稿报告](reports/icml2027_pre_submission_review.md) 和 [审计记录](audits/reproducibility_manifest.json)。本地统一图表由 `python -B tools/icml_figures.py` 生成。P0 封存、盲测协议和统计状态见 [P0 状态](study/P0_status.md) 与 [材料护照](study/P0_material_passport.md)。源代码安装入口由 `pyproject.toml` 提供，推理权重可放在仓库根目录 `weights/`，也可用 `EVOWORLD_WEIGHTS` 或 `EvoWorldLean(..., weights=...)` 显式指定。

P0 统计命令如下。起点聚类区间已经实际生成，跨 seed 工具在缺少最终 seed 表时会安全地记录 `NOT_AVAILABLE`，盲测工具只接受 `end_test` 之后的新原始观测。

```sh
python -B tools/bootstrap_ci.py
python -B tools/cross_seed_ci.py
python -B tools/run_blind_holdout.py --help
```

## 用原始数据复评

自备原始文件，按 [样例](study/paths.example.json) 准备 paths.json。CSV 删除 date 后的列顺序必须和原文件一致，PEMS 取第一个特征。切分和指纹见 [datasets.json](study/datasets.json)。Windows 使用默认单进程。多进程参数依赖 Linux fork。输出目录和文件应为空或不存在。

```sh
python -B -m evoworld_lean evaluate --task ETTh1 --input data/ETTh1.csv --output etth1_eval.csv
python -B study/replay.py --paths paths.json --out check
python -B study/linear.py --paths paths.json --out runs
python -B study/nlinear.py --paths paths.json --out normalized
```

evaluate 用整个对齐文件逐步评估一个任务，加 --limit 3 可作小样本测试。replay 检查九个任务的原始抽样起点。两种对照各拟合 60 次，训练段和起点边界相同，输入长度与算力预算不同。实跑使用同一标准化缓存，按原始路径重跑时将先验证标准化指纹。日志位于 evidence/logs。

```python
import numpy as np
from evoworld_lean import EvoWorldLean
m = EvoWorldLean('ETTh1')
x = np.load('aligned_ETTh1.npy')      # 原始单位，行是时间，列是变量
y0 = m.start(x[:m.first])             # 此时没看见第 m.first 行
y1 = m.update(x[m.first])             # 该行真实到达，预测起点加一
print(y1[:96].shape, m.weights.shape)
```

单次命令可用 `python -B -m evoworld_lean predict --task ETTh1 --input observed.csv --horizon 96 --output future.npy`。observed.csv 必须从原始首行开始，只包含已观测历史。要复现在线反馈应从规定首起点启动再逐行更新，可传 --start 11520 重放 ETTh1。以末尾直接冷启动时，外层误差记录从空开始。

## 精度存档

这三条命令可分别导出独立快照，每次约 524 MB，目的目录必须全新且在仓库外。快照按旧版代码封存，内部包名沿用原实验，具体配置以快照中的 configuration.json 为准。主模型不读取这些快照，不能按测试集选择其中一个拼接。

```sh
python -B tools/export_record.py constrained ../PrecisionArchive
python -B tools/export_record.py single ../SingleAverageArchive
python -B tools/export_record.py mse ../MinimumMSEArchive
```

全表 MSE 最低的一行是 0.246324 / 0.283575，波形略升。MAE 最低的另一行是 0.246381 / 0.283574，只留原始评估记录。不要把两行的最低值拼成一个模型。evidence/records/archive_build 和 evidence/ablation/EvoWorld-Ablation.zip 仅作来源审计，内部构建脚本依赖旧实验工作区。成品快照可直接按上面的导出命令复用。

