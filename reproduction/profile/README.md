# Profile 冻结推理复现

这是历史双滞后实验第二轮的 Profile。它是 347 项探索记录中平均 MAE 最低的配置。按各任务的预测长度等权、再按九个任务等权，历史 MSE 为 0.2477037930，MAE 为 0.2834846668。结果来自多轮探索，不能解释为独立盲测。

## 从原始数据重跑

在仓库根目录下运行。选择新的输出目录，其上级目录须已存在。代码要求 Linux、Python 3.10、g++ 和本目录 requirements.txt 中的依赖。此轮版本见 execution.json。

```bash
python -B reproduction/profile/run.py --run reproduction/profile_run_01 --workers 14 --gpus 0,1
```

两个 GPU 编号是示例。按可用设备调整，只有一张卡时可写 `--gpus 0`。若环境已设置 CUDA_VISIBLE_DEVICES，编号相对于可见设备。Traffic、Electricity 的主预测和修正在本次复跑中使用 NVIDIA V100。其余计算使用 CPU。省略 `--gpus` 时全部使用 CPU，宽表速度和临界选择结果可能不同。单项检查可运行以下命令。

```bash
python -B reproduction/profile/run.py --run reproduction/profile_check_01 --tasks ETTh2 --workers 4
```

上面两条命令均从原始输入开始，不读取已有实验分数来决定预测。复跑需约 30 GiB 的临时磁盘空间，建议预留 35 GiB 以上。可在运行目录的 logs 中查看每个任务的进度。

## 输入、预测与检查

1. `generate.py` 依据仓库根目录的 `study/paths.example.json` 读取 `data/` 中九套原始表，按 `reports/datasets.json` 的标准区间切分。每项都用冻结权重中的均值和标准差核对全段指纹，随后按时间生成主预测及校正量。每条预测仅使用其起点前可观察到的历史。
2. `generate.py` 的 review 步骤按已经完整揭晓的误差重建 Dual 和 FirstLag 的候选轨迹。新生成的 `work/`、`review/` 可以同时供另外两项复现使用。两个目录的 `<任务名>.ready` 只在相应输出写完后生成。请等所有依赖它们的作业完成后再处理这些临时文件。
3. `score.py` 在内存中分通道重新计算 Dual、FirstLag，再计算 R、P、K、Q 和日周日历预测。K 用训练段在本地重新拟合，其余需要的拟合器与神经网络使用 `stats/` 和 `weights/` 中的冻结参数。每 12 步更新已到期残差，计算 Profile 的水平与波形组合。没有保存额外的 28 GiB 通道预测副本。每个分片首个通道还执行截断前缀、未来扰动及独立计分检查。
4. `verify.py` 最后读取历史对照 `reference.csv`，逐项核对 30 个任务与预测长度组合、191,596 条有效起点记录，以及每行的六个误差指标。每个指标的绝对误差容限为 0.000001。完整历史训练中的参数搜索和模型训练不在复跑范围内。

仅复核本次已保存的结果可运行 `python -B reproduction/profile/verify.py`。复核另一次运行可附加 `--run reproduction/profile_run_01`。该检查不重复 GPU 推理。不要使用 Python 的 `-O` 模式，它会关闭数值与时序断言。

## 输出

| 文件 | 内容 |
|---|---|
| results/profile_summary.json | 九任务均值、覆盖数量、最大历史差值和通过状态 |
| results/profile_lengths.csv | 每个任务与长度的六项指标 |
| results/profile_tasks.csv | 每个任务内先按长度取均值 |
| results/profile_comparison.csv | 每项复算值、原始记录和绝对差值 |
| results/profile_checks.csv | 分片覆盖、独立计分、前缀及未来扰动检查 |
| execution.json 和 logs/ | 本轮执行命令、软件与设备配置、各步骤日志 |

`source.sha256` 记录从历史代码和权重中提取的文件。保留的 `source/` 只用于核对算法来源，其中原脚本含旧工程的相对路径。实际执行入口是 `run.py`，它调用 `generate.py` 与 `score.py`，不执行 `source/` 下的旧脚本。原实验的两个串行阶段在 `score.py` 中合并，计算结果在内存中传递。原始数据与权重随本地私有仓库保存，公开前应分别确认分发权限。
