# Dataset setup and integrity

The clean delivery does not duplicate the large GCC and SWIM traces. Copy the already verified files into:

```text
dataset/gcc.trace
dataset/swim.trace
```

Expected SHA-256:

| File | SHA-256 |
|---|---|
| `gcc.trace` | `7d2a87f2a12b3f6aae1e6164ae31e8dbe44f3e508e23e4be65f2723afb31fcb7` |
| `swim.trace` | `1202a223f9c6cf0f6499ab46212915573976adb9870857ce9f68301344a27a86` |

Verify on macOS:

```bash
shasum -a 256 dataset/gcc.trace dataset/swim.trace
```

Each file must contain 1,000,000 chronological records. Each line is an eight-digit hexadecimal address, one space, and an uppercase `R` or `W`. Do not replace these traces with generated data.

The original project already contains verified processed CSVs and Phase-2 arrays. To rebuild Phase 1 from the raw traces, run `python3 app/run.py`. Rebuilding replaces processed/result outputs, so retain the frozen supplied results for academic reproduction.
