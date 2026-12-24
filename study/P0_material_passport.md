# P0 material passport

## Material identity

- Repository: `EvoWorld Unified World State`
- Scope: independent repository only
- Frozen model: EvoWorld Lean inference bundle
- Archived weight files: 28, SHA-256 checked
- Primary metrics: MSE, MAE, 12-step level error, 12-step wave error
- Origin archive: `evidence/origins/*.npz`

## Provenance and access

The original nine raw data files are not inside this repository. The intended
read-only remote host was checked twice and timed out during the SSH banner
exchange. No remote file, GPU, job, or training output was read. The new blind
holdout protocol consequently remains ready but has no post-development rows
to consume.

## Reproducibility state

`PARTIALLY_REPRODUCIBLE` is the correct status. Frozen inference, checksums,
tests, report regeneration, and origin-cluster bootstrap are executable.
Full training, a genuinely new-time blind score, and final cross-seed
confidence intervals are unavailable because their source materials are not
archived.

## Statistical interpretation

The reported intervals are descriptive moving-block bootstrap intervals over
forecast origins. They account for local origin dependence, use 2,000 draws,
seed `20261224`, and average horizons within task before averaging the nine
tasks. They are not seed intervals and do not establish external validity.

The audit screened for selective reporting, repeated test use, look-elsewhere
effects, treating origins as independent, cross-paper baseline mismatch,
post-hoc metric choice, hidden future information, missing-data effects,
aggregation reversal, numerical nondeterminism, and causal overclaiming. The
remaining material risks are the absent blind period, absent seed mapping,
and cross-paper rather than unified baseline evidence.

## Current decision

The repository is a strong frozen-system audit package. It is not yet a
complete ICML 2027 reproducibility package. The three release blockers are
listed in `study/P0_status.md` and must be closed before making a full
retraining or blind-generalization claim.
