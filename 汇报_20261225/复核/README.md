# 实验表复核与图表重建

以下命令在汇报材料根目录执行。旧报告的逐长度表保存在[原横向逐长度.csv](输入/原横向逐长度.csv)，重建时请使用这份原表。资料包内保留评分、汇总、索引和日志。训练数据与模型权重留在服务器原实验目录。

## 只用随附数据复核

以下核对仅使用 Python 3.8 以上的标准库，不需要联网、模型权重或 GPU。

~~~sh
python3 -B 复核/verify.py
~~~

核对内容包括 347 组完整记录、每组 30 个长度组合、三级汇总、50 个优于 Lean 的删减配置、PEMS 两组逐窗评分与抽样子集、两份动力系统 VPT 存档。压缩的[历史逐长度表](历史逐长度.csv.zip)与[来源索引](历史来源索引.csv)配套使用，记录标识为 source 和 arm 的组合。各来源可能重复报告同一对照。

## 在 v100 上从项目记录重建 CSV 和图表

在时序系统调研目录下的 EvoWorld 或原汇报目录中使用。下列命令把结果写到新建的“重建”子目录。推荐 Python 3.11、pandas、NumPy、Matplotlib 和 Noto Sans CJK 字体。

~~~sh
python -B 复核/data.py --root .. --inputs 复核/输入 --out 重建
python -B 复核/figures.py --out 重建
~~~

第一步读取 EvoWorld-20261224、EvoWorld-history 及随附的 PEMS 逐窗误差。第二步重绘横向表、历史版本图和动力系统图，分别输出 PNG 和 SVG。PDF、Excel 和文字说明保留本次汇报的版本。若仅重绘图，可先把“数据”目录复制到“重建”中，再执行第二步。

## 用已选定的 ConDyGNet 权重复评

需要 v100 上完整的同级项目目录。推荐使用 Python 3.11、PyTorch 2.6 以上、NumPy、pandas 和 scikit-learn。使用 CPU 推理，未启用训练或搜索。

~~~sh
python -B 复核/replay_pems.py --root .. --out 复评 --batch 4 --threads 4
cp 复核/输入/*_train.log 复核/输入/原横向逐长度.csv 复评/
python -B 复核/data.py --root .. --inputs 复评 --out 重建复评
~~~

先按原适配方式复算步长 12 的测试，核对记录中的 MSE、MAE，再按步长 1 对全部测试窗口预测。全起点评测直接读取训练段尺度数据，不再用测试段拟合变换。模型内部仍按原逻辑对最近输入窗做归一化。设备、算子或批量不同可能使末位有浮点差异。

- 正式输入来自“历史/公开世界模型/FOSA-World/SpectralFlow_20261214/formal/data”下的两份 NPZ，读取 x 数组，核对 datasets.json 的 scaled_sha256。PEMS03 训练段、验证段、测试段右端点依次为 15,724、20,966、26,208，PEMS08 为 10,713、14,284、17,856。区间左闭右开。
- ConDyGNet 的模型与权重在 ConDyGNet_PEMS_adapt_20261225，测试日志分别为 test_PEMS03.log、test_PEMS08_gpu0.log。使用通过独立测试的 full10 权重。PEMS03 的 no-inverse 运行和小样本调试运行均不混入主表。
- Lean 的逐起点误差来自 EvoWorld-20261224/evidence/origins 下两份 NPZ 的 48_Lean 数组。每行提取 MSE、MAE。未运行新的 Lean 训练。
- [PEMS03 复评记录](输入/PEMS03.json)和[PEMS08 复评记录](输入/PEMS08.json)包含检查点标识、散列值、数据指纹、端点和分数。原训练日志的报错发生在训练结束后的批量评测。独立测试的退出码为 0，原始测试日志单独保存。
- [动力系统初次记录](输入/current_vpt.csv)与[第二次记录](输入/r2_vpt.csv)的 main、direct、field 和 field_direct 分别对应完整闭环、一次性、仅三维核和三维核一次性预测。VPT 越大越好。主测试、补充一、补充二和独立新起点分别对应 main、fresh、third 和 independent 四组初值。

## 来源完整性

[来源文件指纹](来源文件.sha256)中的相对路径以服务器上的“时序系统调研”为根。在此汇报根目录执行以下命令即可检查本次使用的 38 份关键文件。新实验或后续覆盖可能使散列改变，届时应按日期核对来源版本。

~~~sh
(cd ../.. && sha256sum -c 汇报_20261225/复核/来源文件.sha256)
~~~

来源指纹里若仍写着旧汇报目录，以本目录随附日志和冻结仓库为准。

[查看检查摘要](../项目检查摘要.md) · [返回汇报报告](../EvoWorld综合汇报.md)
