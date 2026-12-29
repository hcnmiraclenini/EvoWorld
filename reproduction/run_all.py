"""Fresh joint replay. Run with -B from a Linux source checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from verify import HERE, ROOT, compare, inside, manifests, reference


def cleanup(profile, tasks):
    # Only intermediary files created in this fresh, verified run. Never use a glob
    # or recurse. Unexpected names or links leave the whole scratch set intact.
    candidates = []
    for folder, pattern in [
        ("work", r"(?P<task>\w+)(?:\.ready|\.[0-9]+(?:\.npy|\.delta\.npy|\.fixed\.npz))"),
        ("review", r"(?P<task>\w+)\.(?:npz|ready)"),
    ]:
        for p in inside(profile / folder).iterdir():
            m = re.fullmatch(pattern, p.name)
            if (not m or m.group("task") not in tasks or p.is_symlink()
                    or not p.is_file() or p.stat().st_nlink != 1):
                raise RuntimeError(f"Unexpected scratch file {p}, skipping cleanup")
            candidates.append(inside(p))
    for p in candidates:
        p.unlink()
    print("Removed", len(candidates), "temporary files from this run only")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--quick", action="store_true", help="ETTh2 only, all four horizons")
    ap.add_argument("--workers", type=int, default=12, help="CPU worker budget per phase")
    ap.add_argument("--gpus", default="", help="Optional comma-separated visible GPUs for the two wide datasets")
    ap.add_argument("--keep-work", action="store_true", help="Retain this run's large intermediate files")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.name) or args.workers <= 0:
        ap.error("Use a simple run name and a positive worker count")
    if not __debug__ or not sys.platform.startswith("linux") or not shutil.which("g++"):
        ap.error("Use Linux with g++, Python >= 3.10, without -O")
    if args.gpus and not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpus):
        ap.error("Use visible device numbers such as --gpus 0,1")
    manifests()
    _, tasks = reference()
    if args.quick:
        tasks = ["ETTh2"]
    base = inside(HERE / "runs" / args.name)
    if base.exists():
        ap.error("Choose a fresh run name. Existing outputs are never overwritten.")
    base.mkdir(parents=True)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PROFILE_RUN", "EVOWORLD_WEIGHTS", "EVOWORLD_CONFIG"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               TMPDIR=str(base), HOME=str(base), CUDA_CACHE_DISABLE="1", XDG_CACHE_HOME=str(base))
    profile, pair = base / "profile", base / "pair"
    params = ["--workers", str(args.workers)]
    if args.gpus:
        params.extend(["--gpus", args.gpus])
    commands = [
        ["reproduction/profile/run.py", "--run", str(profile.relative_to(ROOT)), *params],
        ["reproduction/pair/run.py", "--run", str(pair.relative_to(ROOT)),
         "--profile-run", str(profile.relative_to(ROOT)), "--jobs", str(args.workers)],
    ]
    if args.quick:
        for command in commands:
            command.extend(["--tasks", "ETTh2"])
    with (base / "plan.json").open("x") as f:
        json.dump(dict(**vars(args), commands=commands, python=sys.version), f, indent=2)
    print("Fresh run:", base.relative_to(ROOT), flush=True)
    for command in commands:
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, "-B", "-s", "-u", *command],
                       env=env, cwd=ROOT, check=True)
    compare(profile, pair, base / "comparison", tasks)
    if not args.keep_work:
        cleanup(profile, tasks)
    print("Results:", (base / "comparison/summary.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
