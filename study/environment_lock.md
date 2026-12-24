# Environment and release lock

## What is sealed

The independent repository records the source commit, Python interpreter,
distribution metadata, runtime module versions, CUDA availability, data
fingerprints, weight SHA-256 values, and commands in
`audits/reproducibility_manifest.json`. The frozen inference bundle contains
28 checksummed files and is verified by `python -B -m evoworld_lean verify`.

The observed audit environment was Windows 10, Python 3.9.16, CPU PyTorch
runtime `2.7.0+cpu`, NumPy `2.0.2`, and pandas `2.3.3`. The installed torch
distribution metadata reports `2.5.1` while the imported runtime reports
`2.7.0+cpu`. This mismatch is recorded as an anomaly and is not presented as
a clean environment lock. CUDA was unavailable.

## Installation boundary

`python -m pip install -e . --no-deps --no-build-isolation` passed in the
audited checkout. A build-isolated install could not be completed in this
network-restricted environment because fetching the build dependency was
blocked by DNS. The wheel intentionally does not embed the roughly 524 MB
weight directory. The public API now accepts an explicit `weights=` path and
the environment variable `EVOWORLD_WEIGHTS`, so a release bundle can keep
weights beside the installed package and still use the same code path.

The source checkout remains the only fully self-contained release form at
this time. A clean release package still needs a tested lockfile or container and
a separately checksummed weight bundle.

## Commands recorded

```text
python -B -m evoworld_lean verify
python -B -m unittest discover -s tests -v
python -B tools/check_records.py
python -B tools/compare.py
python -B tools/icml_figures.py
python -B tools/bootstrap_ci.py
python -B tools/cross_seed_ci.py
python -B tools/run_blind_holdout.py --help
```

The manifest is regenerated after repository changes. It records the final
commit and the return code and output tail for each command.
