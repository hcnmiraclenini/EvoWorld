# P0 evidence status

This file records the actions that were actually run for the three ICML
reproducibility items. It does not claim a blind result or a cross-seed result
when the required source artifact is absent.

## Remote availability check

The intended read-only host is `V100_32g_8_3`. The check used:

```powershell
ssh -o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=35 V100_32g_8_3 "hostname; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; find /root/data3/huangchanni/moe/ts_restart/时序系统调研/EvoWorld -maxdepth 2 -type f | head -80"
```

Two attempts timed out during SSH banner exchange. No remote directory was
read, no GPU or job was inspected, and no remote training command was started.
The remote run is therefore `BLOCKED_REMOTE_UNAVAILABLE`.

## Origin-cluster uncertainty

`tools/bootstrap_ci.py` resamples contiguous forecast-origin blocks from the
archived `evidence/origins/*.npz` arrays. It uses seed `20261224`, 2,000
replicates, and block length `max(48, H)` clipped to the number of origins.
The report `reports/bootstrap_ci.csv` contains task and horizon rows. The
equal-task summary is in `reports/bootstrap_summary.csv`. These are descriptive
origin-cluster intervals, not independent seed intervals.

```text
python -B tools/bootstrap_ci.py
```

The final EvoWorld artifacts do not encode a task-to-seed mapping. Consequently
`reports/seed_summary.csv` records `final_lean_cross_seed=NOT_AVAILABLE` and
does not fabricate a standard deviation.

The fail-closed entry point `tools/cross_seed_ci.py` writes the same state to
`evidence/statistics/cross_seed_status.json`. It accepts an explicit
`evidence/statistics/seed_metrics.csv` table when the final seed-to-weight
mapping is recovered, then computes per-task sample standard deviations and
small-sample t intervals.

## Locked blind holdout

`study/blind_holdout_protocol.md` fixes the boundary before any new rows are
read. `tools/run_blind_holdout.py` verifies the original-unit column shape,
requires a start at or after `end_test`, uses the hash-locked `end_train`
prefix, warms the frozen stream with real rows only, and records the source
SHA-256 and all four metrics.

```text
python -B tools/run_blind_holdout.py --task ETTh1 \
  --input data/ETTh1_future.csv --output blind/ETTh1.json \
  --start 14400 --horizon 336
```

The independent repository has no post-boundary raw observations, so every
blind run is currently `NOT_RUN`. Supplying a file with the full original
prefix and genuinely new rows is a prerequisite for this P0 item.

## P0 completion state

Origin-cluster intervals and executable blind-holdout infrastructure are
complete. Full training/environment sealing, a real blind holdout, and final
cross-seed confidence intervals remain open because the remote host, raw
post-boundary rows, and final seed-to-weight provenance are unavailable.
