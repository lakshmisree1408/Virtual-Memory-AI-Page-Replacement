# Controlled GRU-LRU Hybrid Evaluation

## Decision

**REJECT under the pre-registered acceptance criteria.** Retain Original GRU as the selected project model.

The hybrid reduced aggregate faults by 11,490 (5.27%) and improved 8 of 10 configurations, including a 19.63% aggregate reduction across 32/64-frame cases. It nevertheless exceeded the permitted 1% small-frame regression in SWIM-4 and SWIM-8, so it fails a mandatory acceptance condition.

## Frozen rule

- Normalized GRU margin threshold: 0.10
- GRU-victim recency-percentile threshold: 0.00
- If GRU and LRU agree, use that victim.
- Otherwise use GRU when normalized top-two margin is at least 0.10; fall back to LRU below it.

The thresholds were selected over a predeclared 5 × 4 grid using source steps 700001–850000. The configuration was saved before the single test evaluation on source steps 850001–1000000.

## Fault results

| Dataset | Frames | Original GRU | LRU | Hybrid | Winner |
|---|---:|---:|---:|---:|---|
| GCC | 4 | 34,789 | 36,408 | 34,323 | Hybrid |
| GCC | 8 | 23,656 | 25,295 | 23,278 | Hybrid |
| GCC | 16 | 17,557 | 17,658 | 16,642 | Hybrid |
| GCC | 32 | 13,398 | 12,928 | 11,845 | Hybrid |
| GCC | 64 | 9,471 | 9,117 | 8,258 | Hybrid |
| SWIM | 4 | 48,524 | 53,101 | 49,010 | Original GRU |
| SWIM | 8 | 33,893 | 43,536 | 34,544 | Original GRU |
| SWIM | 16 | 22,106 | 26,576 | 18,630 | Hybrid |
| SWIM | 32 | 10,129 | 7,504 | 7,008 | Hybrid |
| SWIM | 64 | 4,668 | 3,167 | 3,163 | Hybrid |

## Aggregate results

- Original GRU: 218,191 faults
- Hybrid: 206,701 faults
- Saved: 11,490 faults (5.27%)
- GCC reduction: 4.58%
- SWIM reduction: 5.84%
- 32/64 aggregate reduction: 19.63%
- Mean eviction latency: 167.41 µs Original GRU; 182.23 µs hybrid (+8.85%)

## Validation

- 40/40 tests passed.
- Both diagnostic and test-evaluation agents passed.
- No label, future trace, target, or OPT output enters hybrid inference.
- Original checkpoints, datasets, baseline results, V2 results, and dashboard remained unchanged.

