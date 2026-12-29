# Lean 和最低 MSE 两种方案的批量复算

本目录重放完整测试段。建议先在仓库根目录使用统一复现入口。单独运行本步骤需要先用 `reproduction/profile/generate.py` 的 generate 和 review 从九套原始文件生成本轮候选预测、修正量及各候选的逐起点误差。两个方案共享这一步。

## 运行

在仓库根目录执行下面的命令。`--profile-run` 指向上一步的运行目录，里面需要有 `work/` 和 `review/`。两个目录的同一任务都出现 `.ready` 后，该任务即可开始。本步骤依赖 Linux 的 fork、g++ 和仓库的 Python 依赖。建议在空输出目录运行。

```bash
python -B reproduction/pair/run.py \
  --profile-run reproduction/profile \
  --run reproduction/pair/fresh \
  --jobs 8 --wait 10800
```

- `--run` 和 `--profile-run` 均相对于仓库根目录。上例用初次运行路径说明参数，新的运行请填入相应路径。临时编译文件写入本次输出目录中的 `.runtime/`。
- 可用 `--tasks ETTh1` 进行单任务核查。默认运行九任务。等待下一项就绪的秒数由 `--wait` 指定。
- 默认逐项重新计算。只有在同一轮、同一配置意外中断后才应加 `--resume`，该选项复用已完成的任务 JSON。
- 初次复算的完整输出保留在 `results/`，日志见 `logs/batch.log`。

## 计算过程与核对方式

1. 读取根目录 `data/`、`weights/` 和本轮候选预测，验证标准化数据指纹、训练前缀、通道数和起点。各候选的评分只有在目标完全到期后才进入选择器。已有的策略选择和发布成绩不参与推理。
2. Lean 使用 `single_withoutSafe_noNear+rank16+two`，删去 Safe 和 AnnualSafe，保留 Dual。最低 MSE 方案使用 `both_withoutAbsolute_noNear+rank16+two+noLimit`，删去 Absolute，同时运行 Dual 和 FirstLag。两个方案共用实时重建的候选及 R/P/K 三条历史参照，分别计算融合权重。
3. 每一通道分片在内存中重建三个锚点序列。按真实历史更新水平及波形权重，使用 C++ 计分。每一分片的首个通道还用 NumPy 独立核对起点、中点和末起点的有效长度。
4. 各任务汇总时先平均通道与有效起点，再对各有效长度等权平均，最后对任务等权平均。推理结束后才打开 `reports/comparison.csv` 和 `evidence/records/mse_lengths.csv`，核对每个任务、每个长度的起点数与 MSE、MAE、level12、wave12。任一绝对偏差大于 1e-6 时以非零状态退出。

每个任务输出一份 JSON。`Lean.csv` 和 `MSE.csv` 是当轮重新计算的结果，`comparison.csv` 包含逐项差值，`summary.json` 保存两套汇总值和最大偏差。

## 代码来源

`rules.py` 和 `score7.cpp` 来自仓内 `evidence/ablation/EvoWorld-Ablation.zip` 的同名文件。`candidates.py` 从 `../profile/source/restore.py` 的 fixed 函数提取，模型改为显式参数。`run.py` 合并原实验的 rebuild 和 evaluate 两步，使用仓内发布的秩 16 因子和 `evoworld_lean/history.py`，避免落盘大体积的中间预测。此处复现冻结权重的原始批量评估，不执行重新训练。
