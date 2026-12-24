# Reports and figures

## Primary ICML audit

- `icml2027_pre_submission_review.md` is the current ICML-style peer-review report.
- `figures/icml_architecture.svg` is the unified world-state architecture.
- `figures/training_inference.svg` is the offline training and online inference flow.
- `figures/overall_performance.svg` is the nine-task summary.
- `figures/per_task_performance.svg` contains task-level MSE and MAE.

Regenerate the new figures with `python -B tools/icml_figures.py`.

## P0 uncertainty and blind-test artifacts

- `bootstrap_ci.csv` contains deterministic moving-block intervals over the
  archived per-origin metrics.
- `bootstrap_summary.csv` is an equal-task sensitivity summary of those draws.
- `seed_summary.csv` records the missing final seed-to-weight mapping without
  inventing cross-seed statistics.
- `study/blind_holdout_protocol.md` and `tools/run_blind_holdout.py` define a
  locked post-boundary run. The run remains `NOT_RUN` until new raw rows are
  supplied.

## 历史冻结评估

`report.html`, `report.pdf`, `explore.html`, `comparison.csv` and the older figures document the 此前冻结评估. They are retained as provenance. They are not the EvoWorld 主报告 and should be moved under an `archive/` directory for a final paper-only release.
