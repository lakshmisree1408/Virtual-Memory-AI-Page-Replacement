# Presentation outline and speaker notes

## Slide 1 — Project title

**Interactive Virtual Memory & AI-Based Page Replacement Analysis Simulator**  
Computer Organization and Architecture project

**Speaker notes:** Introduce the project as a verified simulator that combines classical virtual-memory algorithms, a causal GRU predictor, real GCC/SWIM traces, and an interactive dashboard.

## Slide 2 — Problem statement

- Page faults require a replacement decision when RAM frames are full.
- Fixed heuristics work differently across workload patterns.
- OPT is ideal but unavailable online because it requires future references.
- Research question: can historical sequence learning improve practical eviction?

**Speaker notes:** Emphasize the causality constraint. The AI policy must act with information available at the current access.

## Slide 3 — Objectives

- Process real traces into 4 KB pages.
- Implement FIFO, LRU, LFU, and OPT correctly.
- Predict next-use distance with a lightweight GRU.
- Compare identical held-out streams and frame counts.
- Visualize RAM state and actual GRU decisions.

**Speaker notes:** Explain that correctness, leakage prevention, and reproducibility are equal priorities with performance.

## Slide 4 — Existing algorithms

- FIFO: earliest loaded page.
- LRU: longest-unused resident page.
- LFU: lowest cumulative frequency; LRU tie-break.
- OPT: farthest actual next use; offline oracle only.

**Speaker notes:** Use one short reference sequence to contrast victim selection. State that OPT sets a lower bound and is not deployable.

## Slide 5 — Proposed GRU approach

Past references → historical features → 16-access GRU window → candidate scores → evict largest predicted distance.

- Recency, cumulative and recent frequency.
- Previous reuse interval and R/W operation.
- Resident-page feature at decision time.
- No future test references.

**Speaker notes:** `next_use_distance` is used only as a training target. At inference, every candidate is scored from causal history.

## Slide 6 — System architecture

Show `docs/ARCHITECTURE.md`:

GCC/SWIM → preprocessing → page sequence → simulator → five policies → evaluation → Streamlit.

**Speaker notes:** Point out the separate offline training path, online GRU inference path, and dotted future-reference link that enters OPT only.

## Slide 7 — Dataset details

| Trace | Accesses | Reads | Writes | Unique pages |
|---|---:|---:|---:|---:|
| GCC | 1,000,000 | 892,816 | 107,184 | 2,852 |
| SWIM | 1,000,000 | 932,830 | 67,170 | 2,543 |

- Hexadecimal addresses with `R/W` operations.
- Address divided by 4,096 to obtain the page.
- Chronological 70/15/15 split.

**Speaker notes:** Stress that raw traces are real and unchanged, and adjacent accesses were never randomly mixed across partitions.

## Slide 8 — GRU architecture

- 8,192 × 12 page embedding.
- 16-event sequence.
- One GRU layer, hidden size 32.
- Candidate head: 51 → 48 → 1 with Softplus.
- 105,841 parameters; CPU inference.

**Speaker notes:** The model is deliberately lightweight. Page hashing controls size but can create collisions.

## Slide 9 — Working demonstration

- Select workload, policy, and frame count.
- Use STEP/RUN/PAUSE/RESET.
- Observe request, status, victim, frames, hits, and faults.
- GRU panel shows actual features, predictions, and selected maximum.

**Speaker notes:** Demonstrate that a hit causes no eviction prediction. On a full-cache miss, show every resident score and the selected victim.

## Slide 10 — Performance comparison

Use the verified dashboard charts. Highlight examples:

- GCC, 8 frames: LRU 25,295 faults; GRU-AI 23,656; OPT 17,634.
- SWIM, 16 frames: LRU 26,576; GRU-AI 22,106; OPT 12,116.
- SWIM, 64 frames: LRU 3,167; GRU-AI 4,668; OPT 2,088.

**Speaker notes:** Show both strengths and weaknesses. Never claim the online GRU should beat OPT.

## Slide 11 — Experimental findings

- GRU-AI beats LRU at 4/8/16 frames on both workloads.
- It beats FIFO in 9/10 and LFU in 10/10 configurations.
- LRU wins at 32/64 frames.
- Ranking-aware GRU-V2 wins only 4/10 versus Original GRU and is rejected.

**Speaker notes:** Explain that V2 helped GCC large-frame cases but harmed SWIM large-frame cases, so it failed generalization and preservation criteria.

## Slide 12 — Limitations and future scope

- Two workloads, one page size, one accepted seed.
- 16-access history and hashed page IDs.
- CPU inference overhead.
- No dirty-writeback or storage-latency model.
- Future: more traces/seeds, calibrated ranking, longer causal context, system-time evaluation.

**Speaker notes:** Separate measured limitations from proposed work. Any future model must use predefined acceptance criteria and preserve causal inference.

## Slide 13 — Conclusion

- Complete, tested virtual-memory simulator.
- Classical policies and oracle benchmark verified.
- Original GRU accepted; V2 scientifically rejected.
- Interactive dashboard makes algorithm and AI decisions inspectable.
- 35 automated tests pass with frozen artifacts preserved.

**Speaker notes:** Close with the main lesson: learned replacement can help, but results depend on workload and capacity, so fair baselines and leakage controls are essential.
