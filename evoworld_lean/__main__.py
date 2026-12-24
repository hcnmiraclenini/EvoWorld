"""Frozen Lean CLI. Raw observations for predict, full aligned files for evaluate."""

from pathlib import Path
import argparse, csv, hashlib
import numpy as np
import torch
from .model import EvoWorldLean, TASKS, DATASETS
from .engine.stream import WEIGHTS  # imported by the two raw-data baseline runners

ROOT = Path(__file__).resolve().parents[1]


def verify():
    count = 0
    for row in (ROOT / "weights.sha").read_text().splitlines():
        expected, name = row.split("  ", 1)
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as f:
            for buf in iter(lambda: f.read(1 << 22), b""):
                digest.update(buf)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum failed for {name}")
        count += 1
    if count != 28:
        raise ValueError("Incomplete manifest")
    print(f"EvoWorld Lean: {count} files verified")


def load_data(path):
    if path.suffix.lower() == ".csv":
        import pandas as pd

        return pd.read_csv(path).drop(columns=["date"], errors="ignore").to_numpy(dtype="f")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            a = f["data"] if "data" in f else f["values"]
            return a[:, :, 0] if a.ndim == 3 else a
    return np.load(path, allow_pickle=False)


def metrics(error):
    mse = np.mean(error**2)
    level = np.mean(error.reshape(-1, 12).mean(1) ** 2)
    whole = np.mean(error.mean(1) ** 2)
    return np.array([level, mse - level, np.mean(abs(error)), mse, whole, mse - whole])


def main():
    p = argparse.ArgumentParser(prog="python -m evoworld_lean")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify")
    for cmd in ["predict", "evaluate"]:
        parser = sub.add_parser(cmd)
        parser.add_argument("--task", required=True, choices=TASKS)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        if cmd == "predict":
            parser.add_argument(
                "--start", type=int, help="First origin to replay. Default: end of file"
            )
            parser.add_argument("--horizon", type=int)
        else:
            parser.add_argument("--limit", type=int, help="Smoke check on first N origins")
    args = p.parse_args()
    if args.mode == "verify":
        return verify()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    m = EvoWorldLean(args.task)
    x = load_data(args.input)
    if args.mode == "predict":
        h = max(m.horizons) if args.horizon is None else args.horizon
        if h not in m.horizons:
            p.error(f"Expected {m.horizons}")
        t = len(x) if args.start is None else args.start
        if t > len(x) or t < m.first:
            p.error(f"Expected {m.first} <= start <= number of rows")
        y = m.start(x[:t])
        for row in x[t:]:
            y = m.update(row)
        with args.output.open("xb") as f:
            np.save(f, y[:h], allow_pickle=False)
        print(f"Lean {m.task} origin={m.origin} horizon={h} choices={m.choices}")
        return
    meta = DATASETS[m.task]
    end = meta["end_test"]
    x = np.ascontiguousarray(x[:end], dtype="f")
    if x.shape != (end, m.channels):
        p.error("Incorrect input dimensions")
    z = m._scale(torch.tensor(x)).T
    if hashlib.sha256(z.tobytes()).hexdigest() != meta["scaled_sha256"]:
        p.error("Input fingerprint mismatch")
    stop = end - min(m.horizons) + 1
    if args.limit is not None:
        if args.limit < 1:
            p.error("Limit must be positive")
        stop = min(stop, m.first + args.limit)
    totals = {h: [] for h in m.horizons}
    for t in range(m.first, stop):
        if t == m.first:
            m.start(x[:t])
        else:
            m.update(x[t - 1])
        pred = m.standardized
        for h in m.horizons:
            if t + h <= end:
                totals[h].append(metrics((pred[:h] - z[t : t + h]).T))
    kind = "full" if stop == end - min(m.horizons) + 1 else "partial"
    with args.output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow("task arm view H count level12 wave12 MAE MSE levelH waveH".split())
        for h, v in totals.items():
            w.writerow([m.task, "Lean", kind, h, len(v), *np.mean(v, 0)])
        avg = np.mean([np.mean(v, 0) for v in totals.values()], 0)
        w.writerow([m.task, "Lean", kind, "avg", stop - m.first, *avg])
    print(f"{m.task} Lean {kind} MSE={avg[3]:.9f} MAE={avg[2]:.9f}")


if __name__ == "__main__":
    main()
