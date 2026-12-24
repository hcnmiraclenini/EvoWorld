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

## Frozen Lean archive

`report.html`, `report.pdf`, `explore.html`, `comparison.csv` and the older figures document the previously frozen Lean evaluation. They are retained as provenance. They are not the primary Unified World State submission report and should be moved under an `archive/` directory for a final paper-only release.
