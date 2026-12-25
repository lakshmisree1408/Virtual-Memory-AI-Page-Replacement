# Interactive Virtual Memory & AI-Based Page Replacement Analysis Simulator

## Abstract

This project implements and evaluates an interactive virtual-memory simulator using real GCC and SWIM memory-reference traces. Hexadecimal addresses are converted into 4 KB virtual pages and processed by FIFO, LRU, LFU, OPT, and a causal GRU-based replacement policy. The GRU learns next-use distance from chronological training data, while online inference uses only historical page, recency, frequency, reuse, operation, residency, and sequence information. On the frozen 150,000-reference test partition of each workload, GRU-AI outperforms LRU at 4, 8, and 16 frames, but LRU is better at 32 and 64. GRU-AI beats FIFO in 9 of 10 configurations and LFU in all 10; OPT remains the unattainable offline oracle. A ranking-aware GRU-V2 was reproduced but rejected because its gains did not generalize across workloads. The final system combines verified policies, leakage tests, reproducible artifacts, and a Streamlit decision walkthrough.

## 1. Introduction

Virtual memory lets processes use a logical address space larger and more flexible than physical RAM. Memory is divided into virtual pages and physical frames. When the requested page is absent, a page fault occurs. If all frames are occupied, the operating system must select a victim page. That choice affects fault rate and application performance.

The project connects conventional operating-system policy analysis with sequence learning. It retains classical baselines, treats OPT as an offline theoretical bound, and asks whether a small recurrent model can exploit historical access structure without violating online causality.

## 2. Problem statement

FIFO, LRU, and LFU summarize history through fixed rules and cannot adapt their eviction objective to all workload patterns. OPT makes ideal choices but requires future references that are unavailable in a real system. The problem is to build a causal learned policy that predicts future reuse from information available at decision time, then evaluate it fairly on the same held-out reference streams as established algorithms.

## 3. Objectives

1. Preserve and strictly parse the downloaded GCC and SWIM traces.
2. Convert addresses to page numbers with a 4 KB page size.
3. Implement deterministic FIFO, LRU, LFU, and OPT policies.
4. Engineer historical-only GRU inputs and target-only next-use labels.
5. Train a lightweight next-use predictor and use it to rank resident pages.
6. Compare hits, faults, rates, improvements, OPT gaps, and latency.
7. Detect leakage, provenance errors, and implementation regressions.
8. Present verified behavior through an interactive dashboard.

## 4. Background and related concepts

### 4.1 Locality and replacement

Temporal locality means recently accessed pages are likely to be reused; spatial/program locality creates recurring groups of pages. LRU models temporal locality, LFU models accumulated popularity, and FIFO ignores reuse information. Workload phase changes and long-range repetition can make any fixed heuristic imperfect.

### 4.2 Recurrent prediction

A gated recurrent unit maintains a compact hidden state over a sequence. Here it encodes the most recent 16 page events and combines that state with features for each resident candidate. The output is a non-negative predicted next-use distance. This is a regression/ranking signal for eviction, not a claim of exact future knowledge.

No external academic references are asserted in this report; the background summarizes standard concepts implemented and tested in the project.

## 5. Existing methods

- **FIFO:** remove the earliest loaded resident page.
- **LRU:** remove the resident page with the oldest access.
- **LFU:** remove the resident page with the lowest cumulative frequency, using least-recent access for ties.
- **OPT (Belady oracle):** remove the resident page whose next use is farthest in the remaining trace; a page never used again has infinite priority.

OPT is evaluated offline only. Its future access is isolated from both GRU policies.

## 6. Proposed methodology

The causal GRU-AI policy maintains per-page and sequence history. Every incoming access updates historical state. On a hit or a fault with a free frame, the model is not needed. On a full-cache fault, the trained model scores every resident using the same causal preprocessing used during training. The policy evicts the maximum prediction.

Training uses actual next-use distance as the target. A 100,000-access horizon represents unknown or more distant reuse through censoring. Targets never become model inputs.

## 7. System architecture

The implementation has four layers:

1. **Data layer:** raw traces, strict preprocessing, processed pages, chronological arrays.
2. **Policy layer:** FIFO/LRU/LFU/OPT plus a stateful GRU-AI policy.
3. **Evaluation layer:** frozen partitions, uniform frames, metrics, plots, diagnostics, integrity hashes.
4. **Presentation layer:** Streamlit selectors, verified charts, RAM frames, playback controls, and actual GRU decision inspection.

The complete Mermaid diagrams are in `docs/ARCHITECTURE.md`.

## 8. Dataset description

Both traces contain 1,000,000 accesses in `hhhhhhhh O` format, where the address is hexadecimal and `O` is `R` or `W`.

| Trace | Reads | Writes | Unique addresses | Unique pages |
|---|---:|---:|---:|---:|
| GCC | 892,816 | 107,184 | 37,697 | 2,852 |
| SWIM | 932,830 | 67,170 | 93,694 | 2,543 |

The conversion is `int(address, 16) // 4096`. Trace order and duplicate accesses are preserved.

## 9. GRU architecture

The accepted model contains an 8,192-bucket, 12-dimensional page embedding; a one-layer GRU with input size 18 and hidden size 32; and a candidate head with 51 inputs, a 48-unit ReLU layer, a scalar linear layer, and Softplus. It has 105,841 parameters.

Event features are recency before access, cumulative frequency, recent-window frequency, previous reuse distance, write flag, and seen flag. Candidate features are current recency, cumulative frequency, recent-window frequency, last completed reuse distance, last-operation flag, seen flag, and residency. Continuous count/distance features use clipped `log1p` scaling relative to the 100,000 horizon.

## 10. Implementation details

`src/preprocessing.py` validates trace syntax and produces page CSVs. `src/policies.py` contains classical policies. `src/phase2/features.py` owns the causal `History`; `targets.py` owns offline labels; `model.py` defines the network; `policy.py` performs one-pass online inference. `src/walkthrough.py` provides deterministic state and playback to the dashboard. `app/streamlit_app.py` reads cached verified CSVs and caches the Original GRU resource.

The dashboard does not retrain or recompute verified benchmark values.

## 11. Experimental setup

- Per-workload chronological split: 70% train, 15% validation, 15% frozen test.
- Test scope: source steps 850,001–1,000,000, 150,000 accesses.
- Frames: 4, 8, 16, 32, 64.
- Empty initial cache and cold history per workload/partition.
- Page size: 4,096 bytes.
- Inference device: CPU; one PyTorch thread in benchmark metadata.
- Identical test sequence for all policies at a given workload.
- OPT alone receives the remaining sequence.

Metrics are faults, hits, rates, improvement versus practical baselines, gap to OPT, and inference latency.

## 12. Results and analysis

### 12.1 Page faults

| Dataset | Frames | FIFO | LRU | LFU | OPT | GRU-AI |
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

Because each run has 150,000 accesses, hits equal `150000 - faults`; rates are those counts divided by 150,000. GRU-AI beats FIFO in every case except SWIM-64 and beats LFU in every case. It beats LRU for both workloads at 4, 8, and 16 frames. At 32 and 64, LRU wins. The result indicates useful learned ordering for constrained caches but weaker calibration/ranking among larger resident sets.

OPT has the lowest faults in every row and is interpreted correctly as the offline bound.

### 12.2 Inference cost

Original benchmark metadata reports CPU microseconds per full-cache-miss eviction batch, including feature construction, forward pass, distance conversion, and argmax. Cost increases with resident candidate count. It is an additional overhead not present in fixed heuristics and must be considered alongside fault reduction.

## 13. GRU-V2 rejection analysis

GRU-V2 kept the architecture and added a 50/50 censored-regression and pairwise logistic-ranking objective. A controlled no-retraining evaluation reproduced all provisional counts exactly.

| Dataset | Frames | Original | V2 | V2 − Original |
|---|---:|---:|---:|---:|
| GCC | 4 | 34,789 | 35,264 | +475 |
| GCC | 8 | 23,656 | 24,666 | +1,010 |
| GCC | 16 | 17,557 | 17,304 | −253 |
| GCC | 32 | 13,398 | 12,635 | −763 |
| GCC | 64 | 9,471 | 9,130 | −341 |
| SWIM | 4 | 48,524 | 47,617 | −907 |
| SWIM | 8 | 33,893 | 35,837 | +1,944 |
| SWIM | 16 | 22,106 | 23,564 | +1,458 |
| SWIM | 32 | 10,129 | 10,753 | +624 |
| SWIM | 64 | 4,668 | 5,663 | +995 |

V2 improved four configurations and worsened six. Although it improved GCC at 32/64, it worsened SWIM at both large sizes and failed preservation at several smaller sizes. Latency was comparable, so rejection was based on generalization and performance, not overhead. The accepted model remains Original GRU.

## 14. Reliability validation

The 35-test suite checks policy counts and victim choices, LFU ties, exhaustive small-trace OPT, malformed inputs, processed-data integrity, exact causal features, future-suffix invariance, target isolation, one-pass streams, GRU maximum-score eviction, counters, and playback transitions. Original model, trace, and result hashes are checked separately. The Original GRU reproduced all frozen rows; V2 reproduced all provisional rows; saved split source steps have zero overlap.

## 15. Limitations

- Two workloads and one page size limit external validity.
- Hashed page tokens may collide.
- The 16-access window may omit long-range context.
- Training examples use sampled shadow-LRU resident candidates.
- One accepted seed does not quantify training variance.
- Cold partition resets differ from a continuously running system.
- Fault counts omit dirty writeback and storage latency.
- The dashboard walkthrough is capped at 5,000 accesses for responsiveness.

## 16. Future scope

- Evaluate more real workloads and page sizes.
- Repeat training across seeds and report confidence intervals.
- Explore workload-conditioned calibration or mixtures without test leakage.
- Compare longer causal windows and collision-resistant page representations.
- Optimize batched inference and quantify end-to-end time saved per avoided fault.
- Model dirty pages, writeback cost, prefetching, and memory pressure changes.
- Define acceptance criteria before training any new model candidate.

## 17. Conclusion

The project delivers a verified simulator rather than a claim of universal AI superiority. The Original GRU makes causal, inspectable eviction decisions and improves over practical baselines in many constrained-frame configurations. LRU remains stronger at larger frame counts, while OPT remains the theoretical oracle. The rejected V2 experiment demonstrates the value of workload-aware validation: a change that helps one trace is not accepted unless it transfers and preserves established strengths. The completed dashboard, documentation, tests, and integrity records provide a reproducible academic demonstration of both traditional and learned page replacement.
