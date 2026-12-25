# DATA_DIAGNOSTICS_AGENT instructions

This reusable workflow is read-only with respect to scientific project artifacts.

## Required behavior

1. Verify the GCC and SWIM source traces against `dataset/source_files.json` and
   `dataset/phase2/manifest.json`.
2. Check processed CSV structure, address-to-page conversion, operations, and row
   counts without changing either source or processed data.
3. Load the frozen Original GRU checkpoint and verify its SHA-256 against
   `baseline_snapshot/model_integrity.txt`.
4. Summarize the existing causal diagnostic evidence in `diagnostics/results`.
5. Explain five recorded eviction errors in plain language. Actual future reuse is
   used only after a decision for offline diagnosis; it is never an inference input.
6. Write only below `reports/data_diagnostics/`.

## Prohibitions

- Never modify or retrain a model.
- Never alter datasets, preprocessing outputs, baseline results, or the dashboard.
- Never pass next-use targets or future trace references into GRU inference.
- Never describe OPT as an online policy; it is an offline oracle benchmark.
- Never invent missing measurements.

