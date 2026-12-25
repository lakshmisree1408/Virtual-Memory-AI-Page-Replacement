# Interactive Virtual Memory & AI-Based Page Replacement Analysis Simulator

An academic Computer Organization and Architecture project that converts real memory-reference traces into virtual-page sequences, simulates classical page-replacement policies, predicts page reuse with a causal PyTorch GRU, and presents verified results through an interactive Streamlit dashboard.

## Enhanced GRU experiment

Across ten held-out GCC and SWIM configurations (4, 8, 16, 32 and 64 frames), E3 recorded **202,561 page faults** against **218,191** for the original GRU. This 7.16% reduction describes the seed-42 run. OPT recorded 157,804 faults using future information.

E3 adds completed reuse intervals and recent working-set membership. See the [feature definitions](src/phase3/config.py), [validation results](results/phase4/validation_comparison.csv) and [held-out comparisons](results/phase4/heldout_selected_comparison.csv). The original GRU remains the reference model.

## Running this repository

The source, model checkpoints and summary results are included. Raw traces and generated training arrays are excluded. Trace-dependent views, tests and training require [local dataset setup](dataset/DATASET_INSTRUCTIONS.md). See [installation](#installation) for the Python environment and [launch](#launch) for the dashboard.

## Problem statement

Operating systems must choose a resident page to evict when a page fault occurs and physical frames are full. FIFO, LRU, and LFU use fixed heuristics. OPT provides a theoretical lower bound but is impossible online because it reads future references. This project investigates whether a GRU trained on historical access behavior can make useful online eviction decisions without future-information leakage.

## Objectives

- Parse and preserve the real GCC and SWIM address traces.
- Convert addresses into 4 KB virtual page numbers.
- Implement and verify FIFO, LRU, LFU, and OPT.
- Train and evaluate a historical-only GRU reuse predictor.
- Evict the resident page with the largest predicted next-use distance.
- Compare faults, hits, rates, baseline improvements, OPT gap, and inference latency.
- Explain decisions through a responsive, interactive dashboard.

## System architecture

```mermaid
flowchart TD
    A[GCC and SWIM traces] --> B[Strict trace preprocessing]
    B --> C[4 KB virtual page-reference sequence]
    C --> D[Page-replacement simulator]
    D --> F[FIFO]
    D --> L[LRU]
    D --> U[LFU]
    D --> O[OPT offline oracle]
    D --> G[GRU-AI causal online policy]
    F --> E[Performance evaluation]
    L --> E
    U --> E
    O --> E
    G --> E
    E --> S[Streamlit dashboard]
    C --> T[Chronological train and validation data]
    T --> M[GRU training: target is next-use distance]
    M --> P[Accepted Original GRU checkpoint]
    P --> G
    H[Historical features only] --> G
    X[Future references] -. offline only .-> O
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the detailed training/inference separation.

## Technologies

- Python 3.9.6
- Streamlit 1.50.0
- PyTorch 2.8.0
- pandas 2.3.3
- NumPy 2.0.2
- Altair 5.5.0
- Python standard-library `unittest`

The verified project runs inference on CPU. A GPU is not required.

## Datasets

`gcc.trace` and `swim.trace` each contain 1,000,000 records. Every record is an eight-digit hexadecimal memory address followed by `R` or `W`, for example `0041f7a0 R`. There is no header. Original trace files remain unchanged.

| Trace | Accesses | Reads | Writes | Unique addresses | Unique 4 KB pages |
|---|---:|---:|---:|---:|---:|
| GCC | 1,000,000 | 892,816 | 107,184 | 37,697 | 2,852 |
| SWIM | 1,000,000 | 932,830 | 67,170 | 93,694 | 2,543 |

Verified SHA-256 values:

- GCC: `7d2a87f2a12b3f6aae1e6164ae31e8dbe44f3e508e23e4be65f2723afb31fcb7`
- SWIM: `1202a223f9c6cf0f6499ab46212915573976adb9870857ce9f68301344a27a86`

The clean final-delivery folder excludes the large raw files. Follow [`dataset/DATASET_INSTRUCTIONS.md`](dataset/DATASET_INSTRUCTIONS.md) to place verified copies locally.

## Preprocessing

Each address is parsed in base 16 and converted with:

```python
page_number = memory_address // 4096
```

Processed CSVs contain `step`, `address`, `address_decimal`, `page_number`, and `operation`. Records remain chronological; they are not sorted, shuffled, deduplicated, or silently skipped.

## Replacement algorithms

- **FIFO:** evicts the page loaded earliest; hits do not reorder the queue.
- **LRU:** evicts the resident page unused for the longest time; hits refresh recency.
- **LFU:** uses cumulative frequency and LRU tie-breaking.
- **OPT:** evicts the resident page whose next reference is farthest away. Pages never used again have maximum eviction priority. OPT is an offline oracle and alone may inspect future references.
- **GRU-AI:** scores all resident pages from causal history and evicts the page with the largest predicted next-use distance.

## GRU architecture

The accepted Original GRU has 105,841 parameters:

- Page-token embedding: 8,192 buckets × 12 dimensions.
- Sequence window: 16 accesses.
- One GRU layer: input size 18, hidden size 32.
- Candidate head: 51 inputs → 48-unit ReLU layer → one Softplus output.
- Prediction horizon: 100,000 accesses.

Historical event features are recency before access, cumulative frequency, recent-window frequency, previous reuse interval, read/write flag, and seen-before flag. Candidate features are current recency, cumulative frequency, recent-window frequency, last completed reuse interval, last-operation flag, seen flag, and residency flag. Page IDs are hashed into embedding buckets.

## Training and inference

`next_use_distance` is an offline training target only. Censored examples use a documented 100,000-access horizon. It is never supplied to online inference.

At inference time, the policy observes only the current page, operation, and accumulated history. On a full-cache miss, it scores every resident page and evicts the maximum predicted distance. The accepted checkpoint is `models/gru_reuse.pt`, SHA-256:

`89a29a6c58c530e8026b97f92b7119030f8ccded440c224fe1e3786a3dd854fe`

## Chronological split

Each workload uses its own chronological split:

- Train: steps 1–700,000 (70%).
- Validation: steps 700,001–850,000 (15%).
- Frozen test: steps 850,001–1,000,000 (15%).

History and cache are reset for each workload and partition. Saved training, validation, and test source-step sets have zero overlap. Model selection uses validation data; the frozen test partition is reserved for evaluation.

## Evaluation metrics

- Total accesses, hits, and page faults.
- Hit rate and page-fault rate.
- GRU fault reduction versus FIFO, LRU, and LFU.
- Fault gap between GRU-AI and OPT.
- CPU inference latency per full-cache-miss eviction batch.

## Verified frozen-test results

Every row uses the same 150,000-reference held-out workload partition and an initially empty cache.

| Dataset | Frames | FIFO | LRU | LFU | OPT | Original GRU |
|---|---:|---:|---:|---:|---:|---:|
| GCC | 4 | 44,902 | 36,408 | 76,228 | 27,605 | 34,789 |
| GCC | 8 | 30,434 | 25,295 | 61,606 | 17,634 | 23,656 |
| GCC | 16 | 20,799 | 17,658 | 46,180 | 12,122 | 17,557 |
| GCC | 32 | 15,142 | 12,928 | 31,650 | 8,519 | 13,398 |
| GCC | 64 | 10,781 | 9,117 | 19,468 | 5,870 | 9,471 |
| SWIM | 4 | 63,909 | 53,101 | 56,691 | 41,172 | 48,524 |
| SWIM | 8 | 50,523 | 43,536 | 43,366 | 26,266 | 33,893 |
| SWIM | 16 | 33,217 | 26,576 | 30,973 | 12,116 | 22,106 |
| SWIM | 32 | 12,676 | 7,504 | 18,802 | 4,412 | 10,129 |
| SWIM | 64 | 4,548 | 3,167 | 8,429 | 2,088 | 4,668 |

Original GRU beats LRU at 4, 8, and 16 frames on both workloads. LRU is better at 32 and 64. GRU-AI beats FIFO in 9 of 10 configurations and LFU in all 10. OPT remains best because it is the oracle benchmark; the project does not claim that an online model should beat OPT.

## GRU-V2 experiment

`models/gru_reuse_v2.pt` used the same architecture and features with a combined censored-regression and pairwise-ranking objective. Controlled reproduction showed gains for GCC at 16/32/64 and SWIM at 4, but losses in six configurations, including both SWIM 32/64 cases. V2 therefore failed the cross-workload and preservation criteria and was rejected. The dashboard continues to use Original GRU and excludes V2 from verified charts.

## Limitations

- Evaluation covers two workloads and one page size.
- Page hashing can create embedding collisions.
- Sequence history is limited to 16 accesses.
- Training candidates originate from sampled shadow-cache states.
- Only one accepted training seed is reported.
- CPU inference adds overhead relative to fixed heuristics.
- The main dashboard walkthrough uses the first 5,000 references for responsiveness.
- Dirty-page writeback cost and prefetching are outside the scope.

## Installation

Python 3.9.6 is the verified runtime. From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Launch

```bash
python3 -m streamlit run app/streamlit_app.py --server.port 8502
```

Open <http://localhost:8502>.

## Testing

```bash
python3 -m unittest discover -s src -p 'test*.py' -v
python3 -m src.verify_outputs
```

The current suite contains 35 tests covering baseline correctness, OPT oracle behavior, causal features, target isolation, leakage resistance, GRU victim selection, counters, and playback controls.


## Project guide

- [Dashboard](app/streamlit_app.py) and [workflow agents](agents/README.md)
- [Classical policies](src/policies.py) and [enhanced GRU training](src/phase4/train.py)
- [Architecture](docs/ARCHITECTURE.md) and [project report](docs/PROJECT_REPORT.md)
