# Original GRU checksum correction

Date: 2026-10-10

The checksum previously recorded in `baseline_snapshot/model_integrity.txt` was stale and did not identify any model checkpoint in the project.

Previous recorded value:

```text
89a29a6c58c530e802f7fc2f1e91001fe05fed14c1b55595ea462baba4e0aeb5
```

Corrected value:

```text
89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe
```

Independent identity evidence:

- The checkpoint loads successfully with `state_dict` and embedded `config`.
- Its embedded configuration exactly matches `results/phase2/model_config.json`.
- `results/phase2/evaluation_metadata.json` records the corrected checksum.
- The current checkpoint exactly reproduces all frozen GCC and SWIM Original-GRU hit/fault counts at 4, 8, 16, 32, and 64 frames.
- The archived Phase-2 result CSV is byte-identical to the active verified result CSV.

Only the stale checksum record was corrected. The checkpoint, datasets, algorithms, and benchmark results were not modified.
