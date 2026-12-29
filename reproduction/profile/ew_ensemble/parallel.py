"""Optional multi-process CPU evaluation. Workers only share frozen inputs by fork."""

import multiprocessing as mp
from pathlib import Path
import torch
from .batch import generate
from .corrections import corrections
from .backtest import Replay

_model = _raw = _sim = None


def _forecast(args):
    lo, hi, path = args
    generate(_model, _raw, lo, hi, path)
    corrections(_model, _raw, lo, path)


def _sums(pair):
    return {k: x.numpy() for k, x in _sim.pool_sum(pair).items()}


def _scores(pair):
    return _sim.channel_scores(pair)


def _pool(workers, method, jobs):
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(method, jobs)


def rolling(model, raw, first, stop, directory, workers, precomputed=None):
    """Split at origins for forecasts and at channels for the delayed feedback."""
    global _model, _raw, _sim
    if workers == 1 and precomputed:
        replay = Replay(model, raw, first, precomputed)
        replay.merge([replay.pool_sum((0, model.d.c))])
        return replay.collect([replay.channel_scores((0, model.d.c))])
    if workers < 2 or workers > min(model.d.c, stop - first):
        raise ValueError("Workers cannot exceed the channel or origin count")
    if "fork" not in mp.get_all_start_methods() or torch.get_num_threads() != 1:
        raise ValueError("Use --workers 1 on Windows. Fork workers need --threads 1.")
    files = [Path(directory) / f"part{i}.npy" for i in range(workers)]
    n = stop - first
    c = model.d.c
    chunks = [
        (first + i * n // workers, first + (i + 1) * n // workers, path)
        for i, path in enumerate(files)
    ]
    channels = [(c * i // workers, c * (i + 1) // workers) for i in range(workers)]
    try:
        _model, _raw = model, raw
        if precomputed:
            files = precomputed
        else:
            _pool(workers, _forecast, chunks)
        _sim = Replay(model, raw, first, files)
        parts = _pool(workers, _sums, channels)
        _sim.merge([{k: torch.from_numpy(v) for k, v in part.items()} for part in parts])
        return _sim.collect(_pool(workers, _scores, channels))
    finally:
        _model = _raw = _sim = None
