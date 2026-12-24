"""Create a local reproducibility audit record for the source checkout."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def run(command: list[str], timeout: int = 300, env=None):
    started = datetime.now(timezone.utc).isoformat()
    try:
        p = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout,
                           env=env,
                           encoding="utf-8", errors="replace")
        return {"command": " ".join(command), "started_utc": started,
                "returncode": p.returncode, "status": "pass" if p.returncode == 0 else "fail",
                "stdout_tail": p.stdout[-2000:], "stderr_tail": p.stderr[-2000:]}
    except Exception as exc:
        return {"command": " ".join(command), "started_utc": started, "status": "error",
                "error": repr(exc)}


def main():
    OUT.mkdir(exist_ok=True)
    datasets = json.loads((ROOT / "evoworld_lean" / "datasets.json").read_text(encoding="utf-8"))
    weights = {}
    for line in (ROOT / "weights.sha").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        observed = sha256(path)
        weights[name] = {"expected_sha256": expected, "observed_sha256": observed,
                         "bytes": path.stat().st_size, "match": expected == observed}
    manifest = {
        "schema": "evoworld-reproducibility-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "EvoWorld Unified World State",
        "git_commit": git_commit(),
        "source_checkout_scope": True,
        "full_training_reproduction": False,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "distribution_versions": {name: version(name) for name in ["torch", "numpy", "pandas", "setuptools", "pip"]},
        "runtime_module_versions": {},
        "torch_cuda": None,
        "seeds": {"joint_protocol": {"model": "5527+s", "memory": "9107+s",
                   "batch_order": "7241+s", "training": "29+s", "seeds": [0, 1, 2]},
                  "frozen_inference": "deterministic stateful replay, no online parameter training"},
        "data_fingerprints": {task: {"scaled_sha256": spec["scaled_sha256"],
            "train_end": spec["end_train"], "validation_end": spec["end_val"],
            "test_end": spec["end_test"], "channels": spec["columns"]}
            for task, spec in datasets.items()},
        "weights": weights,
        "commands": ["python -m pip install -e .", "python -B -m evoworld_lean verify",
            "python -B -m unittest discover -s tests -v", "python -B tools/check_records.py",
            "python -B tools/figures.py", "python -B tools/report.py",
            "python -B -m evoworld_lean evaluate --task ETTh1 --input data/ETTh1.csv --output etth1_eval.csv --limit 3",
            "python -B tools/bootstrap_ci.py",
            "python -B tools/cross_seed_ci.py",
            "python -B tools/run_blind_holdout.py --help"],
        "known_limits": [
            "Raw nine-dataset files are not shipped. Full evaluate/replay needs paths.json and original CSV/NPZ files.",
            "The final Lean training and model-selection pipeline is not shipped as a complete executable chain.",
            "Requirements are ranges rather than a lock file. This record is the tested environment snapshot.",
            "The public-baseline table mixes paper protocols and is descriptive, not a unified fair re-run."],
        "installation_checks": {
            "editable_no_build_isolation": "pass in the audited source checkout",
            "editable_with_build_isolation": "not completed in the sandbox because build dependency download was blocked by DNS",
            "wheel_weight_bundle": "not self-contained because root weights/ are not package data",
        },
    }
    try:
        import torch
        manifest["runtime_module_versions"]["torch"] = torch.__version__
        import numpy
        manifest["runtime_module_versions"]["numpy"] = numpy.__version__
        try:
            import pandas
            manifest["runtime_module_versions"]["pandas"] = pandas.__version__
        except Exception as exc:
            manifest["runtime_module_versions"]["pandas_import_error"] = repr(exc)
        manifest["torch_cuda"] = {"version": torch.__version__, "cuda_version": torch.version.cuda,
            "available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
    except Exception as exc:
        manifest["torch_cuda"] = {"import_error": repr(exc)}
    manifest["commands_run"] = [
        run([sys.executable, "-B", "-m", "evoworld_lean", "verify"]),
        run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"], 600),
        run([sys.executable, "-B", "tools/check_records.py"], 600,
            {**dict(__import__("os").environ), "PYTHONIOENCODING": "utf-8"}),
        run([sys.executable, "-B", "tools/compare.py"], 600),
        run([sys.executable, "-B", "tools/icml_figures.py"], 300),
        run([sys.executable, "-B", "tools/bootstrap_ci.py"], 600,
            {**dict(__import__("os").environ), "OMP_NUM_THREADS": "1",
             "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
        run([sys.executable, "-B", "tools/cross_seed_ci.py"], 300),
        run([sys.executable, "-B", "tools/run_blind_holdout.py", "--help"], 300)]
    path = OUT / "reproducibility_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
