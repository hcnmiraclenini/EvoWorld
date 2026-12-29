"""Second pass. Rebuild the MAE correction, and score two fixed experts separately."""

from pathlib import Path
import numpy as np
import torch


def metrics(e):
    e = e.double()
    m = e.unflatten(-1, (-1, 12)).mean(-1)
    level = m.square().mean((1, 2))
    mse = e.square().mean((1, 2))
    whole = e.mean(-1).square().mean(1)
    return torch.stack((level, mse - level, e.abs().mean((1, 2)), mse, whole, mse - whole), 1)


@torch.inference_mode()
def corrections(model, raw, first, path, limit=1450):
    path = Path(path)
    d = model.d
    a = np.load(path, mmap_mode="c")
    n = path.with_suffix(".delta.npy")
    if n.exists():
        raise FileExistsError(n)
    out = np.lib.format.open_memmap(n, mode="w+", dtype="float32", shape=a.shape)
    x = (raw - model.p["mu"]) / model.p["std"]
    device = model.device
    if device.type == "cuda":
        limit = 4000
    x = x.to(device)
    result = {}
    for key in ["Median", "Absolute"]:
        for h in model.hs:
            result[key + "_" + str(h)] = []
    for j in torch.arange(len(a)).split(max(1, limit // d.c)):
        ix = (j + first).to(device)
        v = torch.from_numpy(a[int(j[0]) : int(j[-1]) + 1])
        z, med, ab = model.other(x, ix, v.to(device))
        if not torch.isfinite(z).all():
            raise ArithmeticError("invalid memory correction")
        out[int(j[0]) : int(j[-1]) + 1] = z.cpu().numpy()
        for h in model.hs:
            keep = ix[ix + h <= len(x)]
            if not len(keep):
                continue
            y = x[keep[:, None] + torch.arange(h, device=device)].transpose(1, 2)
            for k, pred in [("Median", med), ("Absolute", ab)]:
                result[k + "_" + str(h)].append(metrics(pred[: len(keep), :, :h] - y).cpu().numpy())
    out.flush()
    with path.with_suffix(".fixed.npz").open("xb") as f:
        np.savez(f, **{k: np.concatenate(z) if z else np.zeros((0, 6)) for k, z in result.items()})
