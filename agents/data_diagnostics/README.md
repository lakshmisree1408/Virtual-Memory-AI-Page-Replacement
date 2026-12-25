# Bot 1 — Data Diagnostics

`run.py` is an independently invokable, deterministic diagnostic workflow. It
checks trace and checkpoint integrity, validates processed page rows, loads the
Original GRU, summarizes archived causal diagnostics, and creates five readable
eviction examples.

Run from the project root:

```bash
python3 agents/data_diagnostics/run.py
```

Quick smoke test:

```bash
python3 agents/data_diagnostics/run.py --smoke
```

Outputs are written only to `reports/data_diagnostics/`.

