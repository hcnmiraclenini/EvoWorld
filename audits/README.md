# Audit records

`reproducibility_manifest.json` is a local snapshot of the tested source-checkout environment, commands, weight hashes, dataset fingerprints and known limits.

The audit scope is frozen inference and result-table regeneration. It does not certify that the historical training pipeline can be rerun from zero. The raw nine-dataset files are not part of this repository. `evidence/origins/*.npz` contains the archived per-origin metrics used to rebuild aggregate tables.

Regenerate the record from the repository root with

```text
python -B tools/audit_repo.py
```
