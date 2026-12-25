# Validation instructions

Use Python 3.9.6 from the project root.

## Syntax

```bash
python3 -m py_compile app/streamlit_app.py
```

## Complete automated suite

```bash
python3 -m unittest discover -s src -p 'test*.py' -v
```

Expected result: **35 tests, 0 failures**.

## Output verification

```bash
python3 -m src.verify_outputs
```

## Dashboard

```bash
python3 -m streamlit run app/streamlit_app.py --server.port 8502
```

Check GCC and SWIM, every algorithm, frames 4/8/16/32/64, STEP/RUN/PAUSE/RESET, and playback speed. With GRU-AI and a full-cache fault, confirm every resident receives a real predicted distance and the maximum score is evicted.

## Frozen-file integrity

```bash
shasum -a 256 models/gru_reuse.pt dataset/gcc.trace dataset/swim.trace \
  results/phase2/ai_comparison.csv
```

Expected Original GRU SHA-256: `89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe`.
