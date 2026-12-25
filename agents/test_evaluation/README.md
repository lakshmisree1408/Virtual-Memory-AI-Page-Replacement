# Bot 2 — Test and Evaluation

`run.py` runs the existing regression suite, verifies frozen checkpoint identity,
checks evaluation consistency, and exports a compact verified performance table.

Run from the project root:

```bash
python3 agents/test_evaluation/run.py
```

Quick smoke test (integrity and table validation without spawning tests):

```bash
python3 agents/test_evaluation/run.py --smoke
```

Outputs are written only to `reports/test_evaluation/`. This version deliberately
does not train or evaluate GRU-V2.

