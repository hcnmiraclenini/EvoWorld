"""Fail-closed cross-seed summary for an explicit per-seed metric table.

Expected input: evidence/statistics/seed_metrics.csv with columns
task,seed,MSE,MAE,level12,wave12. The current independent archive does not
contain this table. In that case this tool records NOT_AVAILABLE and exits
without inventing seed variation. If the table is supplied later, it computes
per-task sample mean, sample standard deviation, and a small-sample t interval.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "evidence" / "statistics" / "seed_metrics.csv"
OUTPUT = ROOT / "evidence" / "statistics" / "cross_seed_ci.csv"
STATUS = ROOT / "evidence" / "statistics" / "cross_seed_status.json"
METRICS = ["MSE", "MAE", "level12", "wave12"]
# Two-sided 95% t critical values for the small seed counts likely here.
T_CRIT = {1: float("nan"), 2: 12.7062047364, 3: 4.30265272975,
          4: 3.18244630528, 5: 2.7764451052, 6: 2.57058183661,
          7: 2.44691185114, 8: 2.36462425101, 9: 2.30600413503,
          10: 2.26215716285}


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not INPUT.exists():
        status = {
            "status": "NOT_AVAILABLE",
            "input": str(INPUT.relative_to(ROOT)),
            "reason": "No per-seed metric table is archived; final Lean artifacts lack seed mapping.",
            "required_columns": ["task", "seed", *METRICS],
        }
        STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        if OUTPUT.exists():
            OUTPUT.unlink()
        print(STATUS)
        return

    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"task", "seed", *METRICS}
    missing = required.difference(rows[0] if rows else {})
    if missing:
        raise ValueError(f"seed_metrics.csv missing columns: {sorted(missing)}")

    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        task = row["task"]
        for metric in METRICS:
            value = float(row[metric])
            if math.isfinite(value):
                grouped.setdefault((task, metric), []).append(value)

    output_rows = []
    for (task, metric), values in sorted(grouped.items()):
        n = len(values)
        mean = sum(values) / n
        if n > 1:
            sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
            critical = T_CRIT.get(n, 1.96)
            half = critical * sd / math.sqrt(n)
            low, high = mean - half, mean + half
        else:
            sd, low, high = float("nan"), float("nan"), float("nan")
        output_rows.append({
            "task": task, "metric": metric, "n_seeds": n,
            "mean": mean, "sd": sd, "ci95_low": low, "ci95_high": high,
        })
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    STATUS.write_text(json.dumps({
        "status": "COMPUTED", "input": str(INPUT.relative_to(ROOT)),
        "method": "mean, sample SD, two-sided 95% t interval by task and metric",
    }, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()

