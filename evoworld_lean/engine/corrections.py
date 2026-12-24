"""Compute both mean/shape decompositions."""
import torch

def metrics(e):
    e = e.double()
    m = e.unflatten(-1, (-1, 12)).mean(-1)
    level = m.square().mean((1, 2))
    mse = e.square().mean((1, 2))
    whole = e.mean(-1).square().mean(1)
    return torch.stack((level, mse - level, e.abs().mean((1, 2)), mse, whole, mse - whole), 1)


