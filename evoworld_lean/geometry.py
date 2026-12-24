"""Shared orthogonal projections for scoring, feedback and prediction."""
import numpy as np

BLOCK = 12

def components(blocks):
    """Return compressed block means and zero-mean shape, preserving leading axes."""
    if blocks.shape[-1] != BLOCK:
        raise ValueError("Expected a complete 12-step block")
    level = blocks.mean(-1, keepdims=True)
    return level, blocks - level

def split_error(error):
    """Per-array MSE, MAE, squared level error, squared shape error."""
    x = np.asarray(error, dtype=np.float64)
    if x.shape[-1] % BLOCK:
        raise ValueError("Forecast length must be divisible by 12")
    mean, wave = components(x.reshape(*x.shape[:-1], -1, BLOCK))
    return np.array([np.mean(x*x), np.mean(np.abs(x)), np.mean(mean*mean), np.mean(wave*wave)])

def project_and_mix(frame, weights, spans):
    """Equation 5 in the report. A single block projection for all four sources."""
    result = []
    for j, (l, h) in enumerate(spans):
        x = frame[:, :, l:h].astype("d").reshape(len(frame), frame.shape[1], -1, BLOCK)
        mean, wave = components(x)
        a = np.einsum("cf,fcij->cij", weights[:, j, 0], mean)
        b = np.einsum("cf,fcij->cij", weights[:, j, 1], wave)
        result.append((a+b).reshape(frame.shape[1], h-l))
    return np.concatenate(result, -1).T

