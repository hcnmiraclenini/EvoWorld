# Final EvoWorld training provenance

The independent repository preserves the final inference artifacts and the
historical joint-training protocol. It does not contain a complete executable
chain that starts from raw nine-task files and recreates the final EvoWorld
weights. The following items are therefore explicitly separated.

| Item | Status | Evidence |
|---|---|---|
| Frozen inference weights | sealed | `weights.sha`, 28 files, `python -B -m evoworld_lean verify` |
| Training/validation/test boundaries | sealed | `evoworld_lean/datasets.json`, data fingerprints |
| Historical joint-training protocol | protocol only | `evidence/joint_protocol.md` |
| Final weight to seed mapping | missing | `evidence/statistics/cross_seed_status.json` |
| Complete raw-data training script | missing | no final EvoWorld trainer is shipped |
| Optimizer, checkpoint and early-stop logs | missing | not present in the independent archive |

The protocol records the earlier seed formulas and causal split rules. Those
records support a future rerun, but they do not prove that the frozen weights
were produced by one of those seeds. No seed variance is imputed from the
protocol. A paper claim of end-to-end retrainability must wait until the
trainer, logs, seed-to-file manifest, and environment image are archived.

The new `tools/cross_seed_ci.py` is deliberately fail-closed. It computes
intervals only after an explicit `evidence/statistics/seed_metrics.csv` is
supplied with task, seed, MSE, MAE, level12 and wave12 columns.
