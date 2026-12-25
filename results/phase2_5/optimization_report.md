# Phase 2.5 diagnostic and optimization report

Original checkpoint SHA256: `89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe`

The original model is retained unchanged. The controlled experiments changed only the causal eviction score by adding a weighted current-recency term. No future trace values or next-use targets enter inference. Sequence lengths 32/64 and larger hidden models were recorded as follow-up candidates but were not selected without a separate retraining run.

## Measured variants

See `experiment_comparison.csv` for every workload, frame size, and variant. Positive improvement means fewer faults than the named baseline. OPT is oracle-only.

## Selection

The original Phase-2 GRU remains the reference model. A calibrated variant is selected only if it improves 32/64 frames without materially sacrificing 4/8/16; this decision must be read directly from the measured CSV rather than inferred from prediction loss.
