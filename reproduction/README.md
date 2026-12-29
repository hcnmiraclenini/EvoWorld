# EvoWorld 三套冻结模型复现

这里保存了 2026-12-28 在服务器上从九个原始文件开始的重跑记录。三套方案共用输入和部分底层候选，每套都重新计算完整测试段。各条结果代表已经选定的单一方案。历史成绩参与过选型，不能把这组测试当作全新的盲测。

## 从仓库根目录开始

使用 Linux，确认可用的 Python 环境有 PyTorch、NumPy、pandas 和系统编译器 g++。本次 Python 3.10.18，PyTorch 2.9.1+cu128，NumPy 1.26.4，pandas 2.3.3，g++ 9.4.0。原始批量评估对 Traffic、Electricity 使用 NVIDIA V100，对其余数据使用 CPU。测试环境的 Python 可执行文件是 `/root/data1/anaconda3/bin/python`。

下列命令均在 `EvoWorld-20261224/` 下执行。无需安装本项目，也无需配置历史实验目录。第一条只读验证存档与这轮的结果（仅需 Python 3.8 以上的标准库），第二条从原始数据跑一个完整的 ETTh2，第三条重跑全部 9 个任务。

```bash
python -B reproduction/verify.py
python -B reproduction/run_all.py --quick --workers 4
python -B reproduction/run_all.py --gpus 0,1 --workers 14
```

GPU 号码按运行时可见的空闲卡选择，只有一张卡时用 `--gpus 0`。不指定 GPU 时在 CPU 上运行，宽表耗时会增加，临界位置可能有数值差异。本轮重跑使用服务器上的 4 号与 0 号卡，Profile 各阶段的命令记录在 [执行记录](profile/execution.json)，Lean 和最低 MSE 两套批量评分使用 21 个 CPU 工作进程。全量建议为临时文件预留 35 GiB 以上。每次从空目录生成预测，输出保存在 `reproduction/runs/<时间戳>/`，也可以用 `--name` 自定新的英文名。校验成功后仅自动移除这一轮的临时预测，传入 `--keep-work` 可留存，失败时保留现场。通过 `python -B reproduction/verify.py --run <名称>` 可以再核对该次输出。

## 如何判定复现

- 每个方案覆盖完整 9 个任务和 30 个任务与预测长度组合。每个方案共有 191,596 个起点与长度的组合。先在数据集内等权平均各预测长度，再对 9 个数据集等权平均。
- 每行核对方案、起点数、MSE、MAE、12 步水平和波形误差。对照来自 [347 组历史记录的逐长度表](../汇报_20261225/复核/历史逐长度.csv.zip)。每项绝对误差上限为 0.000001，四项总均值均须与原记录四舍五入到六位小数后一致。
- [三方案汇总](results/summary.csv) · [九任务分项](results/by_task.csv) · [90 项逐长度差值](results/by_horizon.csv) · [机器可读汇总](results/summary.json)
- 附加检查使用 [原版流式接口](../study/replay.py) 重放 376 个起点，全部预测哈希一致，详见 [流式复核](stream_check/replay.csv)。仓库原有 15 个测试也全部通过。

## 结果和路径

| 方案 | MSE | MAE | 30 组四项指标最大绝对差 |
|---|---:|---:|---:|
| Lean 正式主模型 | 0.246610717 | 0.283814361 | 9.515 × 10⁻¹² |
| 历史最低 MSE | 0.246324319 | 0.283574756 | 6.153 × 10⁻¹³ |
| Profile 历史最低 MAE | 0.247703793 | 0.283484667 | 4.542 × 10⁻¹³ |

三个方案各跑了 30 组，全部通过，共 574,788 个起点与长度组合。全量任务按阶段并行执行，本轮 [输入核验](results/input_checks.csv)、[Lean 和最低 MSE 运行日志](pair/logs/batch.log)、[Profile 日志](profile/logs/) 及各项得分均已保留。全量结束后移除了本次产生的 27.91 GiB 临时文件。统一入口另在空目录上做了 [ETTh2 端到端验收](runs/quick_ETTh2/comparison/summary.csv)，三套方案 12 组结果均通过。

- 当前主模型保留根目录的 `evoworld_lean/`、`configuration.json` 和 `weights/`。最低 MSE 版本的独立配置及推理代码保存在 [mse.zip](../evidence/records/mse.zip)，它和主模型的 28 份权重清单相同。两套批量复现使用 [pair/](pair/README.md)，按配置分别选择候选并重算各自的历史参照和融合权重。
- [profile/](profile/README.md) 保留历史最低 MAE 版本的候选引擎、参数、网络和计分代码。每次直接从本仓数据生成候选与修正，按真实观测逐步到期重建选择。对照表仅用于结果核验。该目录的 `source/` 是原始实现的来源备份，复跑使用已整理的脚本。
- [inputs.json](inputs.json) 记录 9 份原始输入的文件路径、字节数、文件哈希、标准化后全段哈希、时间边界和预测长度。ETTh1、ETTh2、ETTm1、ETTm2、Weather、PEMS03、PEMS08 与原封存文件哈希相同。Electricity、Traffic 保存原始 CSV，历史运行用的是 NPZ，两种容器字节不同。九套数据用于推理的全部标准化数值均与封存指纹一致。
- [冻结文件清单](bundle.sha256) 覆盖复现入口、批量算法、根目录推理代码、配置和对照资料。程序还会核验 `weights.sha`、`profile/source.sha256`、`profile/weights.sha` 和九份原始文件。全量批量计算与流式预测在个别临界选择上可能不同，以上数字沿用原始批量协议。
- 本次补齐的范围是冻结权重推理与重新评分。早期训练教师、完整训练程序、种子映射和选轮过程没有随仓封存，详见 [训练来源](../study/training_provenance.md)。

## 搬迁

请直接复制 **整个服务器目录**，包括 `data/`、`weights/`、`reproduction/`、`evidence/`、`reports/`、`汇报_20261225/` 等。原仓的 `.gitignore` 忽略了原始数据，单独克隆 Git 不能取得这里新增的所有本地文件。移动到新的位置后先运行 `python -B reproduction/verify.py`，再用 `--quick` 测试编译和推理环境。
