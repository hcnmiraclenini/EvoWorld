"""Command-line inference and complete rolling replay on aligned original-unit data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from . import EvoWorldDual
from .stream import WEIGHTS
from .experts import Experts
from .batch import generate
from .corrections import corrections
from .backtest import Replay, route

ROOT = Path(__file__).resolve().parents[1]


def load_data(file):
    path = Path(file)
    if path.suffix.lower() == ".csv":
        import pandas as pd

        tab = pd.read_csv(path)
        return tab.drop(columns=["date"], errors="ignore").to_numpy(dtype="float32")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as a:
            x = a["data"] if "data" in a else a["values"]
            return x[:, :, 0] if x.ndim == 3 else x
    return np.load(path, allow_pickle=False)


def verify():
    for line in (ROOT / "weights.sha").read_text().splitlines():
        digest, name = line.split("  ", 1)
        h = hashlib.sha256()
        with (ROOT / name).open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                h.update(block)
        if digest != h.hexdigest():
            raise ValueError("Checksum failed for " + name)
        print("OK", name)


def predict(args, raw):
    m = EvoWorldDual(args.task, args.weights, args.policy)
    start = args.start if args.start is not None else len(raw)
    if start > len(raw):
        raise ValueError("Start exceeds history length")
    h = args.horizon or max(m.horizons)
    if h not in m.horizons:
        raise ValueError(f"Expected horizon in {m.horizons}")
    out = m.start(raw[:start])
    for row in raw[start:]:
        out = m.update(row)
    with args.output.open("xb") as f:
        np.save(f, out[:h])
    print(f"{m.task} origin={m.origin} policy={m.policy} choice={m.choice} shape={out[:h].shape}")


def evaluate(args, raw):
    """Batch scoring on all legal origins, no input from a cached experiment."""
    ex = Experts(args.task, args.weights)
    meta = json.loads((ROOT / "reports/datasets.json").read_text())[args.task]
    n = meta["end_test"]
    raw = torch.as_tensor(np.ascontiguousarray(raw[:n]), dtype=torch.float32)
    if raw.shape != (n, ex.d.c):
        raise ValueError(f"Need {n} original rows and {ex.d.c} channels")
    z = (raw - ex.p["mu"]) / ex.p["std"]
    if hashlib.sha256(z.numpy().tobytes()).hexdigest() != meta["scaled_sha256"]:
        raise ValueError(
            "Series differs from the frozen benchmark. Check units, columns, order and length."
        )
    start = ex.p["cold_start"]
    stop = n - min(ex.hs) + 1
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        if args.cuda:
            from .cuda_pass import run

            stats = run(ex, raw, start, stop, temp, args.workers, args.weights)
        elif args.workers != 1:
            from .parallel import rolling

            stats = rolling(ex, raw, start, stop, temp, args.workers)
        else:
            path = Path(temp) / "predictions.npy"
            generate(ex, raw, start, stop, path)
            corrections(ex, raw, start, path)
            sim = Replay(ex, raw, start, [path])
            sim.merge([sim.pool_sum((0, ex.d.c))])
            stats = sim.collect([sim.channel_scores((0, ex.d.c))])
            del sim
    policies = ("Dual", "FirstLag") if args.policy == "both" else [args.policy]
    for k in policies:
        results, decisions = route(ex_names(ex), stats, k)
        with (args.output / (k + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "task",
                    "policy",
                    "H",
                    "origins",
                    "level12",
                    "wave12",
                    "MAE",
                    "MSE",
                    "levelH",
                    "waveH",
                ]
            )
            for h, v in results.items():
                w.writerow([args.task, k, h, len(v), *v.mean(0)])
            avg = np.mean([v.mean(0) for v in results.values()], 0)
            w.writerow([args.task, k, "avg", len(decisions), *avg])
        with (args.output / (k + "_choices.csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["origin", "choice"])
            w.writerows(enumerate(decisions, start))
        print(f"{args.task} {k} MSE={avg[3]:.9f} MAE={avg[2]:.9f}")


def ex_names(ex):
    from .selector import providers

    return providers(ex.p["annual"])


def main():
    parser = argparse.ArgumentParser(prog="python -m ew_ensemble")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    for cmd in ["predict", "evaluate"]:
        p = sub.add_parser(cmd)
        p.add_argument("--task", required=True)
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--weights", type=Path, default=WEIGHTS)
        p.add_argument("--threads", type=int, default=1)
        p.add_argument(
            "--policy",
            choices=["Dual", "FirstLag"] + (["both"] if cmd == "evaluate" else []),
            default="Dual",
        )
        if cmd == "evaluate":
            p.add_argument("--workers", type=int, default=1)
            p.add_argument(
                "--cuda", action="store_true", help="CUDA backbone for Electricity or Traffic"
            )
        if cmd == "predict":
            p.add_argument(
                "--start",
                type=int,
                help="First issue index. Default starts fresh at end of history.",
            )
            p.add_argument("--horizon", type=int)
    args = parser.parse_args()
    if args.cmd == "verify":
        return verify()
    torch.set_num_threads(args.threads)
    raw = load_data(args.input)
    if args.cmd == "predict":
        predict(args, raw)
    else:
        evaluate(args, raw)


if __name__ == "__main__":
    main()
