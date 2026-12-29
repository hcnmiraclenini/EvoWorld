"""Causal batched backbone for rolling evaluations. Each row uses its own origin."""

import time
from pathlib import Path
import torch
import numpy as np


@torch.inference_mode()
def generate(model, raw, first, stop, path, batch=None):
    """Write predictions, never labels. Slice spans [first,stop), absolute row indices."""
    n = model.d.n
    step = batch or {
        "Traffic": 9,
        "Electricity": 16,
        "PEMS03": 18,
        "PEMS08": 32,
        "Weather": 84,
    }.get(n, 96)
    if not model.p["cold_start"] <= first < stop <= len(raw) + 1:
        raise ValueError("forecast range requires observed history through stop-2")
    raw = raw[: stop - 1].contiguous()
    x = (raw - model.p["mu"]) / model.p["std"]
    if not torch.isfinite(x).all():
        raise ValueError("non-finite input")
    start = time.monotonic()
    x = x.to(model.device)
    raw = raw.to(model.device)
    states = model.states(raw, first)
    if Path(path).exists():
        raise FileExistsError(path)
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype="float32", shape=(stop - first, model.d.c, model.d.h)
    )
    for j, origins in enumerate(torch.arange(first, stop).split(step)):
        buf = []
        for t in origins.tolist():
            buf.append(states)
            states = model.advance(states, raw[t - 96])
        bank = [torch.stack(z) for z in zip(*buf)]
        y = model.primary(raw, x, origins.to(model.device), bank)
        if not torch.isfinite(y).all():
            raise ArithmeticError("invalid backbone output")
        out[j * step : j * step + len(origins)] = y.cpu().numpy()
        if j % 16 == 0:
            print(n, first, stop, int(origins[-1]), round(time.monotonic() - start, 2), flush=True)
    out.flush()
    print(n, first, stop, "complete", round(time.monotonic() - start, 2), flush=True)
