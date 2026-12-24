# Locked post-development blind holdout

This protocol is sealed before accessing any new rows. The archived development
boundary is `end_test` in `evoworld_lean/datasets.json`. A blind run must begin
at or after that boundary and use timestamps unavailable to previous selection,
calibration or report generation.

Run from the repository root.

```text
python -B tools/run_blind_holdout.py --task ETTh1 --input data/ETTh1_future.csv --output blind/ETTh1.json --start 14400 --horizon 336
```

The input must start at row zero and preserve original units and column order.
The script records the source SHA-256, origin, horizon, metrics and frozen
selection rule. It refuses an origin before the archived test boundary and never
updates weights or selection parameters.

The current repository does not contain post-boundary raw observations, so the
blind holdout remains `NOT_RUN` until the data owner supplies those files.
