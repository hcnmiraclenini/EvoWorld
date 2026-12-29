"""CUDA first pass in a separate process. Feedback and scoring always use CPU."""

from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from .experts import Experts
from .batch import generate
from .corrections import corrections


def run(model, raw, start, stop, directory, workers, weights):
    from .parallel import rolling

    folder = Path(directory)
    temp_input = folder / "observed.npy"
    np.save(temp_input, raw.numpy())
    path = folder / "predictions.npy"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ew_ensemble.cuda_pass",
            model.d.n,
            str(weights),
            str(temp_input),
            str(path),
        ],
        check=True,
    )
    return rolling(model, raw, start, stop, directory, workers, precomputed=[path])


def main(task, weights, data, output):
    torch.set_num_threads(1)
    if task not in ("Electricity", "Traffic"):
        raise ValueError("CUDA replay is intended only for Electricity and Traffic")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run CPU evaluation instead.")
    if not (Path(weights) / (task + ".scene.pt")).is_file():
        raise FileNotFoundError("Missing CUDA scene checkpoint")
    torch.cuda.set_per_process_memory_fraction(0.48)
    ex = Experts(task, Path(weights), "cuda")
    raw = torch.from_numpy(np.load(data, allow_pickle=False))
    first = ex.p["cold_start"]
    generate(ex, raw, first, len(raw) - min(ex.hs) + 1, Path(output))
    corrections(ex, raw, first, Path(output))


if __name__ == "__main__":
    main(*sys.argv[1:])
