"""Run the EvoWorld forecast from a single history array."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .api import CHANNELS, HORIZONS, WEIGHTS, EvoWorld


def main():
    parser = argparse.ArgumentParser(description="EvoWorld | 96 observed rows → H future rows")
    parser.add_argument("--list", action="store_true", help="list channel counts and horizons")
    parser.add_argument("--task", choices=CHANNELS)
    parser.add_argument("--input", type=Path, help="history .npy, 96 rows, no timestamp column")
    parser.add_argument("--output", type=Path, help="new .npy file")
    parser.add_argument("--h", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--raw", action="store_true", help="use original units for input and output"
    )
    args = parser.parse_args()
    if args.list:
        for name, count in CHANNELS.items():
            print(f"{name:12s}  C={count:3d}  H={HORIZONS[name]}")
        return
    if not all((args.task, args.input, args.output, args.h)):
        parser.error("--task, --input, --output and --h are required for forecasting")
    if args.h not in HORIZONS[args.task]:
        parser.error(f"Choose H from {HORIZONS[args.task]}")
    if args.output.exists() or args.output.suffix.lower() != ".npy":
        parser.error("--output must be a new .npy file")
    torch.set_num_threads(2)
    history = np.load(args.input, allow_pickle=False)
    result = EvoWorld(args.weights, args.device)(args.task, history, args.h, raw=args.raw)
    with args.output.open("xb") as fp:
        np.save(fp, result, allow_pickle=False)
    print(f"EvoWorld {args.task} {history.shape} -> {result.shape}   {args.output}")


if __name__ == "__main__":
    main()
