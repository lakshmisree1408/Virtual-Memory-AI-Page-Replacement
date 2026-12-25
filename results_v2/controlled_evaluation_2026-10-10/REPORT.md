# Controlled GRU-V2 Evaluation Report

## Decision

**REJECT V2. Retain the frozen Original GRU as the project model.**

GRU-V2 improves the larger-frame GCC cases, but it worsens both larger-frame SWIM cases and does not preserve performance across the 4, 8, and 16 frame configurations. Its inference latency is comparable to the Original GRU, so latency is not the reason for rejection.

## Evaluation scope

- Workloads: GCC and SWIM.
- Partition: final 15% of each trace, source steps 850001 through 1000000 (150,000 references).
- State: cold history and empty cache for every workload/model/frame run.
- Frames: 4, 8, 16, 32, 64.
- Device: CPU, one PyTorch thread.
- GRU inputs: one-pass current page and operation streams plus causal historical features.
- OPT: offline oracle and the only policy permitted to inspect future references.

## Checkpoint verification

- V2 SHA-256: `0b04ba9bf1fc98445d59b05280e6fac2f26334772e4c147f7a58128484066617`.
- The checkpoint loaded successfully with `weights_only=True` and entered evaluation mode.
- Architecture: 8,192-entry page embedding (12 dimensions); one-layer GRU with 32 hidden units; 48-unit ReLU head; Softplus scalar output; 105,841 parameters.
- Sequence length: 16; recent-frequency window: 64; prediction horizon: 100,000.
- Inputs match the Original-GRU causal event/query feature definitions.
- Training metadata records 70% train, 15% validation, and 15% frozen test splits, seed 84, 12 epochs, epoch 9 selected using validation loss, and no test-based checkpoint selection.

## Page-fault comparison

| Dataset | Frames | FIFO | LRU | LFU | OPT | Original GRU | GRU-V2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GCC | 4 | 44,902 | 36,408 | 76,228 | 27,605 | 34,789 | 35,264 |
| GCC | 8 | 30,434 | 25,295 | 61,606 | 17,634 | 23,656 | 24,666 |
| GCC | 16 | 20,799 | 17,658 | 46,180 | 12,122 | 17,557 | 17,304 |
| GCC | 32 | 15,142 | 12,928 | 31,650 | 8,519 | 13,398 | 12,635 |
| GCC | 64 | 10,781 | 9,117 | 19,468 | 5,870 | 9,471 | 9,130 |
| SWIM | 4 | 63,909 | 53,101 | 56,691 | 41,172 | 48,524 | 47,617 |
| SWIM | 8 | 50,523 | 43,536 | 43,366 | 26,266 | 33,893 | 35,837 |
| SWIM | 16 | 33,217 | 26,576 | 30,973 | 12,116 | 22,106 | 23,564 |
| SWIM | 32 | 12,676 | 7,504 | 18,802 | 4,412 | 10,129 | 10,753 |
| SWIM | 64 | 4,548 | 3,167 | 8,429 | 2,088 | 4,668 | 5,663 |

## Acceptance assessment

- **32/64 improvement:** GCC improves by 763 and 341 faults. SWIM worsens by 624 and 995 faults. The result is workload-dependent and fails this criterion overall.
- **4/8/16 preservation:** V2 worsens GCC at 4/8 and SWIM at 8/16. It improves GCC at 16 and SWIM at 4. This criterion fails.
- **Consistency:** V2 wins 4 of 10 configurations against the Original GRU and loses 6 of 10. This criterion fails.
- **LRU comparison:** V2 beats LRU in 8 of 10 cases, but loses GCC-64 slightly and loses SWIM-32/64 substantially. It does not repair the larger-frame weakness consistently.
- **Latency:** Reproduced V2 mean eviction-batch inference ranges from about 127 to 240 microseconds, essentially matching the Original GRU in the same run. No unacceptable extra overhead was found.

## Scientific validation

- Original-GRU reproduced faults match all ten frozen benchmark rows exactly.
- Reproduced V2 faults match all ten provisional V2 rows exactly.
- Saved train, validation, and test example source-step sets have zero pairwise overlap.
- V2 pairwise ranking targets are formed only from exact targets within the same workload/access group.
- Online inference uses the shared causal `History` pipeline and receives no target arrays, future indices, or future trace suffix.
- All 35 automated baseline, leakage, policy, and walkthrough tests passed.
- Checkpoint, raw trace, and verified benchmark hashes were unchanged before and after evaluation.

## Recommendation

Keep `models/gru_reuse.pt` as the accepted model and retain `models/gru_reuse_v2.pt` as a rejected experimental artifact. The next research step should diagnose why ranking-aware training transfers to GCC but degrades SWIM, then define a new candidate and acceptance rule before any retraining. Do not promote this V2 checkpoint to the dashboard.
