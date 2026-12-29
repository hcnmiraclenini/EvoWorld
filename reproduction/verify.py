"""Check the three complete rolling runs against the frozen 347-configuration archive."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRICS = ("MSE", "MAE", "level12", "wave12")
LIMIT = 1e-6
SCHEMES = {
    "Lean": ("Prune", "single_withoutSafe_noNear+rank16+two"),
    "MSE": ("Prune", "both_withoutAbsolute_noNear+rank16+two+noLimit"),
    "Profile": ("Lag2", "Profile"),
}


def inside(path):
    p = ROOT / path
    if ".." in p.parts or ROOT not in p.parents or p.resolve() != p:
        raise ValueError(f"Expected a path inside the repository without symlinks: {p}")
    return p


def sha(path):
    h = hashlib.sha256()
    with inside(path).open("rb") as f:
        for block in iter(lambda: f.read(2**21), b""):
            h.update(block)
    return h.hexdigest()


def manifests():
    for source in (ROOT / "weights.sha", HERE / "profile/weights.sha",
                   HERE / "profile/source.sha256", HERE / "bundle.sha256"):
        entries = inside(source).read_text(encoding="utf8").splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            base = ROOT if source.name == "bundle.sha256" else source.parent
            path = inside(base / name)
            if base not in path.parents or sha(path) != expected:
                raise ValueError(f"Hash mismatch: {path}")
        print(source.relative_to(ROOT), len(entries), "verified")
    inputs = json.loads(inside(HERE / "inputs.json").read_bytes())
    paths = json.loads(inside("study/paths.example.json").read_bytes())
    if set(inputs) != set(paths) or len(inputs) != 9:
        raise ValueError("Expected nine raw datasets")
    for task, path in paths.items():
        info = inputs[task]
        if info["file"] != path or info["sha256"] != sha(path):
            raise ValueError(f"Raw file mismatch: {task}")
    print("9 local raw file digests verified")
    with ZipFile(inside("evidence/records/mse.zip")) as z:
        if (z.testzip() or z.read("weights.sha") != inside("weights.sha").read_bytes()
                or json.loads(z.read("configuration.json"))["name"] != SCHEMES["MSE"][1]):
            raise ValueError("MSE snapshot mismatch")
    if json.loads(inside("configuration.json").read_bytes())["name"] != SCHEMES["Lean"][1]:
        raise ValueError("Lean configuration mismatch")


def reference():
    table = {}
    labels = {source: name for name, source in SCHEMES.items()}
    with ZipFile(inside("汇报_20261225/复核/历史逐长度.csv.zip")) as z:
        raw = z.read("历史逐长度.csv").decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(raw)):
        label = labels.get((row["source"], row["arm"]))
        if label is None:
            continue
        key = label, row["task"], int(row["H"])
        if key in table:
            raise ValueError(f"Duplicate historical record: {key}")
        table[key] = row
    meta = json.loads(inside("evoworld_lean/datasets.json").read_bytes())
    expected = {(model, name, h): item["end_test"] - item["first"] - h + 1
                for model in SCHEMES for name, item in meta.items() for h in item["horizons"]}
    if (len(expected) != 90 or sum(expected.values()) != 574788
            or {k: int(v["origins"]) for k, v in table.items()} != expected):
        raise ValueError("Historical rows or rolling-window boundaries do not match")
    return table, list(meta)


def dump_csv(target, rows):
    with inside(target).open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_rows(paths):
    for path in paths:
        with inside(path).open(encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)


def compare(profile, pair, result=None, tasks=None):
    table, all_tasks = reference()
    tasks = tasks or all_tasks
    details, means, bytask = [], [], []
    for model, (_, arm) in SCHEMES.items():
        files = ([profile / "results" / f"{task}.csv" for task in tasks]
                 if model == "Profile" else [pair / f"{model}.csv"])
        rows = {}
        for r in read_rows(files):
            key = model, r["task"], int(r["H"])
            if key in rows or key not in table or r["arm"] != arm:
                raise ValueError(f"Unexpected result or variant: {key}")
            n = int(r.get("origins", r.get("count")))
            ref = table[key]
            if n != int(ref["origins"]):
                raise ValueError(f"Incomplete origins: {key}")
            row = dict(model=model, arm=arm, task=r["task"], H=key[2], origins=n)
            for metric in METRICS:
                value, target = float(r[metric]), float(ref[metric])
                if not (math.isfinite(target) and math.isfinite(value) and value >= 0):
                    raise ValueError(f"Invalid {metric} at {key}")
                row[metric] = value
                row[metric + "_ref"] = target
                row[metric + "_abs_diff"] = abs(value - target)
            if abs(row["MSE"] - row["level12"] - row["wave12"]) > 1e-8:
                raise ValueError(f"Invalid error decomposition: {key}")
            rows[key] = row
        if set(rows) != {k for k in table if k[0] == model and k[1] in tasks}:
            raise ValueError(f"Missing or extra task/horizon rows for {model}")
        details.extend(rows.values())
        cols = [m + s for m in METRICS for s in ("", "_ref")]
        tasks_means = []
        for t in tasks:
            group = [r for r in rows.values() if r["task"] == t]
            avg = {col: fmean(x[col] for x in group) for col in cols}
            tasks_means.append(avg)
            bytask.append(dict(model=model, task=t, **avg))
        macro = {col: fmean(x[col] for x in tasks_means) for col in cols}
        worst = max(row[m + "_abs_diff"] for row in rows.values() for m in METRICS)
        equal6 = all(f"{macro[m]:.6f}" == f"{macro[m + '_ref']:.6f}" for m in METRICS)
        passed = worst <= LIMIT and equal6
        means.append(dict(model=model, tasks=len(tasks), horizons=len(rows),
                          origins=sum(r["origins"] for r in rows.values()), **macro,
                          max_abs_difference=worst, equal_at_6dp=equal6, passed=passed))
        print(model, len(rows), "rows", f"MSE {macro['MSE']:.9f} MAE {macro['MAE']:.9f}",
              f"max |diff| {worst:.3g}", "PASS" if passed else "MISMATCH", flush=True)
    if result:
        inside(result).mkdir(exist_ok=False)
        dump_csv(result / "by_horizon.csv", details)
        dump_csv(result / "by_task.csv", bytask)
        dump_csv(result / "summary.csv", means)
        payload = dict(full=tasks == all_tasks, models=means, tolerance=LIMIT,
                       max_abs_difference=max(m["max_abs_difference"] for m in means),
                       passed=all(m["passed"] for m in means))
        inside(result / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    if not all(m["passed"] for m in means):
        raise ValueError("Results differ from the frozen archive")
    return means


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs-only", action="store_true")
    ap.add_argument("--run", help="Check a fresh run in reproduction/runs/<name>")
    args = ap.parse_args()
    manifests()
    reference()
    if not args.inputs_only:
        if args.run:
            if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
                ap.error("Expected a run name")
            base = inside(HERE / "runs" / args.run)
            plan = json.loads(inside(base / "plan.json").read_bytes())
            compare(base / "profile", base / "pair", tasks=["ETTh2"] if plan["quick"] else None)
        else:
            compare(HERE / "profile", HERE / "pair/results")
