# Reports and figures

## Primary ICML audit

- `icml2027_pre_submission_review.md` is the current ICML-style peer-review report.
- `figures/icml_architecture.svg` is the unified world-state architecture.
- `figures/training_inference.svg` is the offline training and online inference flow.
- `figures/overall_performance.svg` is the nine-task summary.
- `figures/per_task_performance.svg` contains task-level MSE and MAE.

Regenerate the new figures with `python -B tools/icml_figures.py`.

## Frozen Lean archive

`report.html`, `report.pdf`, `explore.html`, `comparison.csv` and the older figures document the previously frozen Lean evaluation. They are retained as provenance. They are not the primary Unified World State submission report and should be moved under an `archive/` directory for a final paper-only release.
