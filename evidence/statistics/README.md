# Archived-origin uncertainty supplement

This directory contains an uncertainty analysis for the frozen per-origin
archive in evidence/origins/*.npz.

## What was run

python -B tools/bootstrap_ci.py (Python/NumPy only)

For every task and forecast horizon, the script samples contiguous blocks of
forecast origins with replacement. The block length is
min(max(48, horizon), number_of_origins). The same sampled indices are used
for Lean and each baseline, so paired baseline-minus-Lean differences retain
origin-level correlation. There are 2,000 bootstrap replicates with NumPy seed
20261224.

The overall estimand is the one used by the frozen result table. It averages
horizons within each task, then gives each of the nine tasks equal weight. It
does not pool all origins, which would let long series dominate.

## Files

- bootstrap_method_ci.csv contains per-task/horizon and nine-task confidence
  intervals for Lean, NLinear720, and Linear96.
- bootstrap_paired_ci.csv contains paired baseline-minus-Lean intervals and
  prob_Lean_lower. A positive difference means Lean has lower error.
- bootstrap_protocol.json records the protocol, estimand, seed, and limits.
- seed_provenance.csv records why cross-seed intervals are unavailable.
- reports/bootstrap_ci.csv is a Lean-only compatibility table.

## Interpretation and limits

The intervals are descriptive 95% moving-block bootstrap intervals for archived
predictions. They account for overlapping origins within a task but do not
represent variation from random initialization, optimizer order, or retraining.
The final Lean weight files do not identify separate seed outputs. Although
evidence/joint_protocol.md lists seed formulas for seeds 0, 1, and 2, no
per-seed metric artifacts are archived, so a cross-seed confidence interval
cannot be reconstructed without rerunning training.

The raw nine datasets and an independent future-period blind-test prediction
archive are also absent from this repository. These results therefore support
uncertainty reporting for the frozen benchmark archive, not a claim of blind
generalization or a replacement for cross-seed retraining.


- tools/cross_seed_ci.py is a fail-closed entry point. It writes cross_seed_status.json=NOT_AVAILABLE when the per-seed metric table is absent and computes small-sample t intervals only after an explicit seed_metrics.csv is supplied.
