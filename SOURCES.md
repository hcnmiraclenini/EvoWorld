# 数据与来源

## 证据范围

本轮为定向文献核对。围绕 TStruct、CARNet、MS-FLOW、长期多变量预测、PEMS 48 步预测、在线组合与延迟标签，在 arXiv、会议论文集和作者公开实现中查找原始表格及设置。以本次实际记录的论文表格为范围。未进行全领域系统综述，不能证明覆盖所有最新方法。

- 论文表必须可定位到本任务和目标长度，同时给出 MSE 与 MAE。PEMS 排除把多长度平均冒充 48 步的记录，排除只有原始尺度 MAE、RMSE 或 MAPE 的表。只报均值的行仅进入均值比较。
- 对输入不同、训练预算不同或能否使用延迟反馈不一致的实验，仅作数值参照。报告中的相同起点实跑只有四组共享线性对照。任务均值优先用作者所列均值，避免把已舍入的数字求平均再当作原论文结果。
- [公开读数](evidence/public.csv) 共 402 行。论文表中转引的方法可能来自其他作者的复现。每行保存实际抄录该数值的表号、来源和 URL。对该文的其他消融表不重复取优。
- 来自同一测试时段的内部筛选、删减及重构不能作为独立盲测。对全表最低值的排序有选择偏差。部分公开论文仍为预印本。

## 逐表索引

| 来源 | 表格和采用范围 |
| --- | --- |
| [TStruct 表 10](https://arxiv.org/pdf/2610.17864#page=28) | 七组长预测，28 项与七个平均值。包含同表的 DUET、PhaseFormer、GTR、CycleNet、TimeEmb、TQNet、PatchTST、DLinear。TStruct 输入 720。ETTm2 的 96 步按主表 0.153，消融表的 0.155 未替换主表。 |
| [MS-FLOW 表 9](https://arxiv.org/pdf/2605.08289#page=16)、[表 11](https://arxiv.org/pdf/2605.08289#page=17)、[会议页面](https://proceedings.mlr.press/v306/zhang26at.html) | 96 输入。按原表记下 ETTh2 的 96 步 0.228 / 0.299 和任务均值 0.306 / 0.355。仅作读数对比。 |
| [CARNet 表 2](https://arxiv.org/pdf/2607.21681#page=10)、[数据切分](https://github.com/adib3552/CARNet/blob/main/data_provider/data_loader.py#L483-L520) | 覆盖所有任务。PEMS 两项首预测位置与本仓不同。 |
| [PAMNet 表 7](https://arxiv.org/pdf/2605.02938#page=13) | PEMS 的 48 步和表中 TQNet、PatchTST、iTransformer。 |
| [VLBM 表 F.4](https://arxiv.org/pdf/2606.02138#page=22)、[CvLoss 表 9](https://arxiv.org/pdf/2608.05742#page=22) | PEMS 分布内 48 步，两列顺序统一为 MSE / MAE。 |
| [PRELUDE 表 II](https://arxiv.org/pdf/2611.15155#page=11) | 仅采用 ETTm1 均值，没有从均值还原任意长度。 |

## 相同起点评估与研究定位

共享线性结构依据 [LTSF-Linear](https://arxiv.org/abs/2205.13504) 及作者 [Linear](https://github.com/cure-lab/LTSF-Linear/blob/main/models/Linear.py)、[NLinear](https://github.com/cure-lab/LTSF-Linear/blob/main/models/NLinear.py)。两种结构采用全部训练窗的最小二乘拟合。原计划见 [study/study.md](study/study.md) 与 [哈希](study/frozen.txt)。随后增加了 [NLinear](study/nlinear.sha) 补充组，未据此改动 Lean。

[深度状态空间模型](https://proceedings.neurips.cc/paper_files/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html)、[CycleNet](https://arxiv.org/abs/2409.18479)、[OneNet](https://arxiv.org/abs/2309.12659) 与 [Proceed](https://arxiv.org/abs/2412.08435) 分别提供状态推演、周期、在线融合及反馈延迟方面的研究背景。此处不对这些广义思想主张首创。

## 内部证据与工具

联合训练设置见 [早期协议](evidence/joint_protocol.md)。训练截止审计见 [审计记录](evidence/training_audit.json)。训练、权重导出和历史回归的对应关系按原实验中的 output_iir9_20261222/main9.py、ensemble_release_20261223/freeze.py、dual_lag_lab_20261223/long.py 与 bank.py 核对。早期全量代码、教师和数据未分发。原冻结清单 [frozen_manifest.sha256](evidence/frozen_manifest.sha256) 属于重构前的归档，现版权重核验用仓库根目录 weights.sha。

研究流程参考 Kassis, Agarwal, He, Patel & Brueckner (2026), [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)。本报告使用机器辅助检索、整理与绘图。原论文数值均应在投稿前按实际采用的论文版本再次确认。
