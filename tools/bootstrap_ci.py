"""Cluster-aware uncertainty for the frozen per-origin archive.

The archive contains one row per forecast origin and four error components
[MSE, MAE, level12, wave12]. Origins overlap in time, so an iid bootstrap
would substantially understate uncertainty. This script uses a moving-block
bootstrap and resamples the same origin blocks for Lean and each baseline.

This is a descriptive uncertainty analysis of archived predictions. It does
not retrain the model and it cannot create cross-seed variation when final
artifacts have no seed-to-weight mapping. The protocol and that provenance
gap are written next to the generated tables.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

# Freeze BLAS threading before importing NumPy for byte-stable resampling.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINS = ROOT / "evidence" / "origins"
EVIDENCE_OUT = ROOT / "evidence" / "statistics"
REPORT_OUT = ROOT / "reports"
TASKS = [
    "ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity",
    "Traffic", "PEMS03", "PEMS08",
]
HORIZONS = {task: ([48] if task.startswith("PEMS") else [96, 192, 336, 720])
            for task in TASKS}
METRICS = ["MSE", "MAE", "level12", "wave12"]
BASELINES = ["NLinear720", "Linear96"]
SEED = 20261224
REPS = 2000


def block_length(horizon: int, n_origins: int) -> int:
    """Use a horizon-scaled dependence block, bounded by archive size."""

    return min(max(48, int(horizon)), max(1, int(n_origins)))


def finite_summary(values: np.ndarray) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(np.mean(finite)), float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    EVIDENCE_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Draws are retained by task and horizon to construct the equal-task,
    # equal-horizon estimand without pooling long and short series.
    method_draws: dict[str, dict[str, list[np.ndarray]]] = {
        method: {task: [] for task in TASKS} for method in ["Lean", *BASELINES]
    }
    diff_draws: dict[str, dict[str, list[np.ndarray]]] = {
        baseline: {task: [] for task in TASKS} for baseline in BASELINES
    }
    method_rows: list[dict[str, object]] = []
    diff_rows: list[dict[str, object]] = []
    legacy_lean_rows: list[dict[str, object]] = []

    for task in TASKS:
        archive = np.load(ORIGINS / f"{task}.npz", allow_pickle=False)
        for horizon in HORIZONS[task]:
            lean = np.asarray(archive[f"{horizon}_Lean"], dtype=np.float64)
            n_origins = int(lean.shape[0])
            length = block_length(horizon, n_origins)
            starts = np.arange(max(1, n_origins - length + 1))
            n_blocks = int(np.ceil(n_origins / length))
            lean_boot = np.empty((REPS, len(METRICS)), dtype=np.float64)
            baseline_values = {
                b: np.asarray(archive[f"{horizon}_{b}"], dtype=np.float64)
                for b in BASELINES
            }
            baseline_boot = {b: np.empty_like(lean_boot) for b in BASELINES}
            paired_boot = {b: np.empty_like(lean_boot) for b in BASELINES}
            for rep in range(REPS):
                chosen = rng.choice(starts, size=n_blocks, replace=True)
                idx = np.concatenate(
                    [np.arange(start, start + length, dtype=np.int64)
                     for start in chosen],
                )[:n_origins]
                lean_boot[rep] = np.nanmean(lean[idx], axis=0)
                for baseline in BASELINES:
                    base = baseline_values[baseline]
                    baseline_boot[baseline][rep] = np.nanmean(base[idx], axis=0)
                    # Positive difference means Lean has lower error than the
                    # baseline, for every metric in this table.
                    paired_boot[baseline][rep] = np.nanmean(base[idx] - lean[idx], axis=0)

            method_draws["Lean"][task].append(lean_boot)
            for baseline in BASELINES:
                method_draws[baseline][task].append(baseline_boot[baseline])
                diff_draws[baseline][task].append(paired_boot[baseline])

            point = np.nanmean(lean, axis=0)
            for method, draws, values in [
                ("Lean", lean_boot, lean),
                *[(b, baseline_boot[b], baseline_values[b]) for b in BASELINES],
            ]:
                for i, metric in enumerate(METRICS):
                    estimate, low, high = finite_summary(draws[:, i])
                    method_rows.append({
                        "scope": "task_horizon", "task": task, "H": horizon,
                        "method": method, "metric": metric, "origins": n_origins,
                        "block_length": length, "bootstrap_reps": REPS, "seed": SEED,
                        "point": float(np.nanmean(values[:, i])),
                        "bootstrap_mean": estimate, "ci_low": low, "ci_high": high,
                    })
                if method == "Lean":
                    legacy_row = {"task": task, "H": horizon, "origins": n_origins,
                                  "block_length": length, "bootstrap_reps": REPS, "seed": SEED}
                    for i, metric in enumerate(METRICS):
                        legacy_row[metric] = float(point[i])
                        _, low, high = finite_summary(draws[:, i])
                        legacy_row[f"{metric}_ci_low"] = low
                        legacy_row[f"{metric}_ci_high"] = high
                    legacy_lean_rows.append(legacy_row)
            for baseline in BASELINES:
                for i, metric in enumerate(METRICS):
                    estimate, low, high = finite_summary(paired_boot[baseline][:, i])
                    point_diff = float(np.nanmean(baseline_values[baseline][:, i] - lean[:, i]))
                    finite = paired_boot[baseline][:, i]
                    finite = finite[np.isfinite(finite)]
                    prob = float(np.mean(finite > 0)) if finite.size else float("nan")
                    diff_rows.append({
                        "scope": "task_horizon", "task": task, "H": horizon,
                        "baseline": baseline, "metric": metric, "origins": n_origins,
                        "block_length": length, "bootstrap_reps": REPS, "seed": SEED,
                        "point_baseline_minus_Lean": point_diff,
                        "bootstrap_mean": estimate, "ci_low": low, "ci_high": high,
                        "prob_Lean_lower": prob,
                    })

    # Equal-weight horizons within each task, then equal-weight the nine tasks.
    overall_method_rows: list[dict[str, object]] = []
    overall_diff_rows: list[dict[str, object]] = []
    for method in ["Lean", *BASELINES]:
        task_means = np.stack([
            np.mean(np.stack(method_draws[method][task], axis=0), axis=0)
            for task in TASKS
        ], axis=0)
        overall_draws = np.mean(task_means, axis=0)
        point = np.mean([
            np.mean([
                np.nanmean(np.asarray(np.load(ORIGINS / f"{task}.npz", allow_pickle=False)[f"{h}_{method}"], dtype=np.float64), axis=0)
                for h in HORIZONS[task]
            ], axis=0) for task in TASKS
        ], axis=0)
        for i, metric in enumerate(METRICS):
            estimate, low, high = finite_summary(overall_draws[:, i])
            overall_method_rows.append({
                "scope": "nine_task_equal_weight", "task": "ALL", "H": "all",
                "method": method, "metric": metric, "origins": "clustered",
                "block_length": "horizon_scaled", "bootstrap_reps": REPS, "seed": SEED,
                "point": float(point[i]), "bootstrap_mean": estimate,
                "ci_low": low, "ci_high": high,
            })
    for baseline in BASELINES:
        task_means = np.stack([
            np.mean(np.stack(diff_draws[baseline][task], axis=0), axis=0)
            for task in TASKS
        ], axis=0)
        overall_draws = np.mean(task_means, axis=0)
        point = np.mean([
            np.mean([
                np.nanmean(np.asarray(np.load(ORIGINS / f"{task}.npz", allow_pickle=False)[f"{h}_{baseline}"], dtype=np.float64)
                           - np.asarray(np.load(ORIGINS / f"{task}.npz", allow_pickle=False)[f"{h}_Lean"], dtype=np.float64), axis=0)
                for h in HORIZONS[task]
            ], axis=0) for task in TASKS
        ], axis=0)
        for i, metric in enumerate(METRICS):
            estimate, low, high = finite_summary(overall_draws[:, i])
            finite = overall_draws[:, i]
            finite = finite[np.isfinite(finite)]
            prob = float(np.mean(finite > 0)) if finite.size else float("nan")
            overall_diff_rows.append({
                "scope": "nine_task_equal_weight", "task": "ALL", "H": "all",
                "baseline": baseline, "metric": metric, "origins": "clustered",
                "block_length": "horizon_scaled", "bootstrap_reps": REPS, "seed": SEED,
                "point_baseline_minus_Lean": float(point[i]),
                "bootstrap_mean": estimate, "ci_low": low, "ci_high": high,
                "prob_Lean_lower": prob,
            })

    write_csv(EVIDENCE_OUT / "bootstrap_method_ci.csv", method_rows + overall_method_rows)
    write_csv(EVIDENCE_OUT / "bootstrap_paired_ci.csv", diff_rows + overall_diff_rows)
    write_csv(REPORT_OUT / "bootstrap_ci.csv", legacy_lean_rows)
    # Compatibility summary regenerated from the same current draws.
    summary = {"scope": "nine_task_equal_weight", "bootstrap_reps": REPS, "seed": SEED}
    for metric in METRICS:
        row = next(r for r in overall_method_rows if r["method"] == "Lean" and r["metric"] == metric)
        summary[metric] = row["bootstrap_mean"]
        summary[f"{metric}_ci_low"] = row["ci_low"]
        summary[f"{metric}_ci_high"] = row["ci_high"]
    write_csv(REPORT_OUT / "bootstrap_summary.csv", [summary])
    seed_rows = [
        {"scope": "final_lean_cross_seed", "status": "NOT_AVAILABLE",
         "reason": "Final .pt/.fit/.K artifacts do not identify separate seed outputs"},
        {"scope": "joint_protocol_seeds", "status": "PROTOCOL_ONLY",
         "reason": "Seeds 0,1,2 and formulas are recorded in evidence/joint_protocol.md; no per-seed metrics are archived"},
    ]
    write_csv(EVIDENCE_OUT / "seed_provenance.csv", seed_rows)
    write_csv(REPORT_OUT / "seed_summary.csv", seed_rows)

    protocol = {
        "archive": "evidence/origins/*.npz",
        "archive_semantics": "per-origin rows [MSE, MAE, level12, wave12]",
        "estimand": "average horizons within each task, then equal average over nine tasks",
        "bootstrap": "moving contiguous blocks sampled with replacement",
        "block_length": "min(max(48, horizon), number_of_origins)",
        "interval": "percentile 2.5th and 97.5th quantiles of bootstrap draws",
        "paired_comparison": "same sampled blocks for Lean and baseline; positive baseline-minus-Lean means Lean lower error",
        "repetitions": REPS,
        "seed": SEED,
        "blas_threads": 1,
        "methods": ["Lean", *BASELINES],
        "cross_seed_status": "unavailable from current artifact archive",
        "limitations": [
            "This is descriptive uncertainty on archived predictions, not a retraining experiment.",
            "Origin blocks account for overlap but do not model between-seed variation.",
            "The raw nine datasets and blind future-period predictions are not shipped in this independent repository.",
        ],
    }
    (EVIDENCE_OUT / "bootstrap_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8",
    )
    print(EVIDENCE_OUT / "bootstrap_method_ci.csv")
    print(EVIDENCE_OUT / "bootstrap_paired_ci.csv")
    print(EVIDENCE_OUT / "seed_provenance.csv")


if __name__ == "__main__":
    main()








