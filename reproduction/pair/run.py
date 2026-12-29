"""Joint, causal batch reconstruction of Lean and minimum-MSE on all nine tasks.

Reads raw data and a fresh backbone run in ../profile. Neither published scores
nor released choices are read during inference. The historical references are
opened only after predictions have been evaluated.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

PAIR = Path(__file__).resolve().parent
ROOT = PAIR.parents[1]
PROFILE = PAIR.parent / "profile"
def local_path(value):
    p = ROOT / value
    if ".." in p.parts or ROOT not in p.parents or p.resolve() != p:
        raise ValueError("Expected a path inside the repository without symbolic links")
    return p

locations = argparse.ArgumentParser(add_help=False)
locations.add_argument("--profile-run", type=local_path, default=PROFILE, help="backbone run directory under repository root")
locations.add_argument("--run", type=local_path, default=PAIR / "results", help="destination under repository root")
location, _rest = locations.parse_known_args()
BACKBONE = location.profile_run
SAVED = location.run
RUNTIME = SAVED / ".runtime"
for p in [SAVED, RUNTIME]:
    if p.is_symlink():
        raise ValueError(p)
    p.mkdir(exist_ok=True, parents=True)
for key in ["HOME", "TMPDIR", "TEMP", "TMP", "TORCH_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR"]:
    os.environ[key] = str(RUNTIME)
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
sys.path[:0] = [str(PAIR), str(PROFILE), str(ROOT / "evoworld_lean")]
import numpy as np
import torch
from ew_ensemble.__main__ import load_data
from ew_ensemble.experts import Experts
from ew_ensemble.backtest import Replay, route, combine, observed, delayed, context
from candidates import fixed
from history import bank, decompose, fit_year
from rules import weights

torch.set_num_threads(1)
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
DATASETS = json.loads((ROOT / "evoworld_lean/datasets.json").read_bytes())
RAW = json.loads((ROOT / "study/paths.example.json").read_bytes())
ARM = [
    ("single_withoutSafe_noNear+rank16+two", "single", "noNear+rank16+two", "withoutSafe"),
    ("both_withoutAbsolute_noNear+rank16+two+noLimit", "both", "noNear+rank16+two+noLimit", "withoutAbsolute"),
]
LABELS = ["Lean", "MSE"]
METRICS = ["level12", "wave12", "MAE", "MSE", "levelH", "waveH"]


def compile_score():
    # Keep compiler intermediates and shared objects entirely within this run.
    out = RUNTIME / ("score7-" + str(os.getpid()) + ".so")
    assert not out.is_symlink()
    subprocess.run(["g++", "-std=c++11", "-O3", "-march=native", "-ffp-contract=off",
                    "-fopenmp-simd", "-fPIC", "-shared", str(PAIR / "score7.cpp"),
                    "-o", str(out)], check=True, cwd=RUNTIME)
    so = ct.CDLL(str(out))
    so.evaluate.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 5
    so.evaluate.restype = None
    out.unlink()
    return so


def causal_selection(stats):
    # Route sees only completed horizon errors (t - h). Never import choices.
    choices = []
    for mask, policies in [(("Safe", "AnnualSafe"), ["Dual"]), (("Absolute",), ["Dual", "FirstLag"])]:
        live = [k for k in replay.names if k not in mask]
        assert live[1] in ("AnnualM", "M")
        cols = [replay.names.index(k) for k in live]
        reduced = {h: s[:, cols] for h, s in stats.items()}
        for policy in policies:
            choices.append(route(live, reduced, policy)[1])
    return np.array(choices)


def pooled(lr):
    return {k: v.numpy() for k, v in replay.pool_sum(lr).items()}


def forecast_block(l, r):
    # Reconstruct only the three selected anchor sequences in memory.
    a, z = replay.read(l, r)
    q = context(d, a, z, l, r)
    f = fixed(model, a, d, l, r, request)
    ob = {u: observed(q, u, h, False) for u, h in replay.spans}
    loc = {u: delayed(a, z, d.ids, d.x[l:r], u, h) for u, h in replay.spans}
    out = torch.full((3, *a.shape), float("nan"))
    for u, h, candidates in combine(model, q, (l, r), ob, loc, replay.pool, replay.bank):
        for j, lookup in enumerate(groups):
            for k, ix in lookup:
                if k in f:
                    rows, values = f[k]
                    out[j, ix, :, u:h] = values[torch.searchsorted(rows, ix), :, u:h]
                else:
                    out[j, ix, :, u:h] = candidates[k][ix]
    assert torch.isfinite(out).all()
    return out.permute(2, 0, 1, 3).contiguous().numpy()


def score_channel(pred, c, acc, check):
    day = d.day
    ft = fit_year(x[c, :meta["end_train"]], day)
    u, yr = decompose(x[c], day, d.h, ft)
    # Released rank-16 factors replace the original pre-export SVD.
    aux = bank(u, yr, ids, day, replay.spans, G, P[c], K[c])
    y = x[c, meta["first"]:]
    assert y.flags.c_contiguous and len(y) == N + H[0] - 1 and y.dtype == np.float32
    zero = np.zeros_like(pred[0])
    gap = 0.0
    for k, pair in enumerate([(pred[0], zero), (pred[1], pred[2])]):
        ps = [*pair, *aux]
        w = weights(ps, x[c], meta["first"], replay.spans, day, [ARM[k]])
        assert w.dtype == np.float64 and w.flags.c_contiguous
        assert w.shape == ((N + 11) // 12, len(H), 1, 2, 7)
        arrays = ps + [zero, zero]
        assert all(p.flags.c_contiguous and p.dtype == np.float32 and p.shape == (N, d.h)
                   for p in arrays)
        ptr = (ct.c_void_p * 7)(*[p.ctypes.data for p in arrays])
        assert acc[k].flags.c_contiguous and acc[k].dtype == np.float64
        lib.evaluate(N, len(y), len(H), 1, ends.ctypes.data, ptr, y.ctypes.data,
                     w.ctypes.data, acc[k].ctypes.data)
        if check:
            # Verify C++ sums by independently constructing forecasts at three origins.
            for i in (0, N // 2, N - 1):
                segments = []
                for j, (lo, hi) in enumerate(replay.spans):
                    if i + hi > len(y):
                        continue
                    raw = np.stack([p[i, lo:hi] for p in ps]).astype("d").reshape(5, -1, 12)
                    mu = raw.mean(-1, keepdims=True)
                    coef = w[i // 12, j, 0, :, :5]
                    v = np.einsum("f,fij->ij", coef[0], mu)
                    v = v + np.einsum("f,fij->ij", coef[1], raw - mu)
                    segments.append(v.flatten())
                    e = np.concatenate(segments) - y[i:i + hi]
                    mse = np.mean(e ** 2)
                    lev = np.mean(e.reshape(-1, 12).mean(1) ** 2)
                    whole = e.mean() ** 2
                    metrics = [lev, mse - lev, np.abs(e).mean(), mse, whole, mse - whole]
                    gap = max(gap, abs(np.asarray(metrics) - acc[k, j, i]).max())
    return gap


@torch.inference_mode()
def block(lr):
    start, stop = lr
    # Working set determined by chunk size, not the total number of channels.
    cap = max(1, 3500000 // (N * d.h))
    acc = np.zeros((2, len(H), N, 6), dtype="d")
    worst = 0.0
    for l in range(start, stop, cap):
        r = min(l + cap, stop)
        pred = forecast_block(l, r)
        for c in range(l, r):
            gap = score_channel(pred[c - l], c, acc, c == start)
            worst = max(worst, gap)
        del pred
    assert worst < 1e-9 and np.isfinite(acc).all()
    print("channel block", task, start, stop, "independent scorer gap", worst, flush=True)
    return acc, worst


@torch.inference_mode()
def run_task(name, jobs):
    global task, meta, H, ends, N, model, replay, d, x, ids, G, P, K, groups, request
    started = time.monotonic()
    task = name
    meta = DATASETS[task]
    H = meta["horizons"]
    ends = np.array(H, dtype=np.int32)
    N = meta["end_test"] - meta["first"] - H[0] + 1
    model = Experts(task, ROOT / "weights")
    raw = torch.tensor(load_data(ROOT / RAW[task])[:meta["end_test"]], dtype=torch.float32)
    paths = sorted((BACKBONE / "work").glob(task + ".[0-9]*.npy"))
    paths = [p for p in paths if p.stem.split(".")[-1].isdigit()]
    assert [p.name for p in paths] == [f"{task}.{j}.npy" for j in range(len(paths))]
    replay = Replay(model, raw, meta["first"], paths)
    d = replay.d
    ids = d.ids.numpy()
    x = d.x.numpy()
    assert hashlib.sha256(x.T.tobytes()).hexdigest() == meta["scaled_sha256"]
    assert x.shape == (meta["columns"], meta["end_test"])
    assert len(ids) == N and d.h == H[-1]
    with np.load(ROOT / f"weights/{task}.fit.npz") as fit:
        assert str(fit["train_sha"]) == hashlib.sha256(x[:, :meta["end_train"]].tobytes()).hexdigest()
        G, P = fit["shared"], fit["personal"]
    with np.load(ROOT / f"weights/{task}.K.npz") as fac:
        K = list(zip(fac["L"], fac["R"]))
    with np.load(BACKBONE / f"review/{task}.npz") as rev:
        assert list(rev["names"]) == replay.names and np.array_equal(ids, rev["origins"])
        stats = {h: rev[f"all_{h}"] for h in H}
        assert all(s.shape[:2] == (N + H[0] - h, len(replay.names))
                   and np.isfinite(s).all() for h, s in stats.items())
    picks = causal_selection(stats)
    assert picks.shape == (3, N)
    groups = [[(k, torch.from_numpy(np.where(row == k)[0])) for k in np.unique(row)] for row in picks]
    request = np.full((2, N), "", dtype="<U12")
    for j, k in enumerate(["Absolute", "Median"]):
        request[j, (picks == k).any(axis=0)] = k
    count = min(d.c, jobs)
    slices = [(d.c * i // count, d.c * (i + 1) // count) for i in range(count)]
    print("routed", task, len(paths), "shards,", count, "workers", round(time.monotonic() - started, 2), flush=True)
    with mp.get_context("fork").Pool(count) as pool:
        parts = pool.map(pooled, slices, chunksize=1)
    replay.merge([{k: torch.from_numpy(v) for k, v in row.items()} for row in parts])
    del parts
    with mp.get_context("fork").Pool(count) as pool:
        scored = pool.map(block, slices, chunksize=1)
    score = sum(a for a, _ in scored) / d.c
    max_gap = max(gap for _, gap in scored)
    records = []
    for k, label in enumerate(LABELS):
        for j, h in enumerate(H):
            n = N + H[0] - h
            v = score[k, j, :n].mean(axis=0)
            assert abs(v[0] + v[1] - v[3]) < 1e-9
            records.append(dict(model=label, task=task, H=h, origins=n,
                                arm=ARM[k][0], **dict(zip(METRICS, v))))
    print("done", task, "seconds", round(time.monotonic() - started, 1), flush=True)
    return dict(records=records, max_scorer_gap=max_gap, seconds=time.monotonic() - started)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(selected):
    files = {task: json.loads((SAVED / f"{task}.json").read_bytes()) for task in selected}
    references = [ROOT / "reports/comparison.csv", ROOT / "evidence/records/mse_lengths.csv"]
    summary = dict(tasks=len(selected), models={},
                   max_scorer_gap=max(v["max_scorer_gap"] for v in files.values()))
    checks = []
    for label, path in zip(LABELS, references):
        rows = [r for task in files for r in files[task]["records"] if r["model"] == label]
        write(SAVED / f"{label}.csv", rows)
        with path.open(encoding="utf-8-sig") as f:
            expected = {(r["task"], int(r["H"])): r for r in csv.DictReader(f) if r["H"].isdigit()}
        keys = [(r["task"], r["H"]) for r in rows]
        assert len(keys) == len(set(keys)) and set(keys) == {k for k in expected if k[0] in selected}
        gaps = []
        for row in rows:
            ref = expected[row["task"], row["H"]]
            assert row["origins"] == int(ref["origins"])
            view = dict(row)
            for key in METRICS[:4]:
                view[key + "_archive"] = float(ref[key])
                view[key + "_gap"] = row[key] - float(ref[key])
                gaps.append(abs(view[key + "_gap"]))
            checks.append(view)
        summary["models"][label] = dict(rows=len(rows), origins=sum(r["origins"] for r in rows),
            max_abs_gap=max(gaps), **{k:float(np.mean([
                np.mean([r[k] for r in rows if r["task"] == t]) for t in selected]))
                for k in METRICS[:4]})
    write(SAVED / "comparison.csv", checks)
    summary["within_1e-6"] = all(x["max_abs_gap"] <= 1e-6 for x in summary["models"].values())
    print(json.dumps(summary, indent=2), flush=True)
    (SAVED / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["within_1e-6"]:
        raise SystemExit("See comparison.csv for deviations >1e-6")


def main():
    global lib
    parser = argparse.ArgumentParser(description=__doc__, parents=[locations])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--wait", type=int, default=0, help="max seconds waiting for the next task")
    parser.add_argument("--resume", action="store_true", help="reuse completed task files in results")
    parser.add_argument("--tasks", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("jobs must be positive")
    lib = compile_score()
    pending = list(dict.fromkeys(args.tasks))
    if args.resume:
        pending = [n for n in pending if not (SAVED / f"{n}.json").is_file()]
    timeout = time.monotonic() + args.wait
    print("waiting for fresh backbone results", pending, flush=True)
    while pending:
        ready = [n for n in pending if all((BACKBONE / d / (n + ".ready")).is_file()
                                            for d in ("work", "review"))]
        if not ready:
            if time.monotonic() >= timeout:
                raise SystemExit(f"Missing backbone files in {BACKBONE} for {pending}")
            time.sleep(5)
            continue
        name = ready[0]
        print("begin", name, time.strftime("%F %T"), flush=True)
        result = run_task(name, args.jobs)
        tmp = SAVED / (name + ".part")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(SAVED / (name + ".json"))
        pending.remove(name)
        timeout = time.monotonic() + args.wait
    summarize(args.tasks)


if __name__ == "__main__":
    main()
