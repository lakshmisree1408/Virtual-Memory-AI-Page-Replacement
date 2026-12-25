# Phase 2 — measured GRU page-replacement experiment

All existing Phase 1 code, original traces, processed CSVs, and results remain byte-identical. This report compares all policies on the same held-out test intervals; it does not reuse full-trace Phase 1 counts.

## Architecture and training

One shared PyTorch model, trained from scratch on GCC and SWIM. 105,841 parameters: shared 8,192 × 12 embedding table, one GRU layer with 32 hidden units, and a 51 → 48 → 1 head with ReLU/Softplus. The output is log(1 + remaining next-use distance).

Each sequence is the latest 16 actual accesses, with hashed page IDs, recency, cumulative frequency, recent-64 frequency, previous inter-access distance, read/write flag, and seen-before flag. The candidate head also receives current recency and residency. All inputs are historical.

70/15/15 chronological split per workload: steps 1–700,000 train; 700,001–850,000 validation; 850,001–1,000,000 test. Feature state and caches start empty for each partition/workload. Sequences never cross these boundaries.

Seed 42; AdamW 0.002; batch size 256; 12 epochs; checkpoint selected at epoch 8 by validation loss. 68,472 training candidate queries; 17,128 validation queries; 17,074 prediction-test queries. Replacement measurements use every one of the 150,000 test accesses per trace.

## Selected-checkpoint prediction metrics

MAE/RMSE are in reference steps and cover uncensored observed targets only. Censored queries still contribute lower-bound loss. These are sampled prediction queries, not every test access.

| Split | Workload | Loss | MAE | RMSE | Exact targets | Censored targets |
|---|---|---:|---:|---:|---:|---:|
| train | COMBINED | 0.680794 | 1,579.96 | 7,188.02 | 67,106 | 1,366 |
| train | GCC | 0.813234 | 2,053.50 | 7,981.55 | 33,370 | 774 |
| train | SWIM | 0.549063 | 1,111.56 | 6,305.62 | 33,736 | 592 |
| validation | COMBINED | 0.796612 | 1,506.88 | 6,497.93 | 16,591 | 537 |
| validation | GCC | 0.887760 | 2,063.91 | 7,742.62 | 8,239 | 295 |
| validation | SWIM | 0.706101 | 957.40 | 4,973.71 | 8,352 | 242 |
| test | COMBINED | 0.814562 | 1,439.91 | 6,362.60 | 16,565 | 509 |
| test | GCC | 0.945749 | 1,895.56 | 7,184.32 | 8,178 | 333 |
| test | SWIM | 0.684172 | 995.61 | 5,443.19 | 8,387 | 176 |

## Complete replacement results

| Trace | Frames | Algorithm | Accesses | Hits | Faults | Hit rate | Fault rate |
|---|---:|---|---:|---:|---:|---:|---:|
| GCC | 4 | FIFO | 150,000 | 105,098 | 44,902 | 70.0653% | 29.9347% |
| GCC | 4 | LRU | 150,000 | 113,592 | 36,408 | 75.7280% | 24.2720% |
| GCC | 4 | LFU | 150,000 | 73,772 | 76,228 | 49.1813% | 50.8187% |
| GCC | 4 | OPT | 150,000 | 122,395 | 27,605 | 81.5967% | 18.4033% |
| GCC | 4 | GRU-AI | 150,000 | 115,211 | 34,789 | 76.8073% | 23.1927% |
| GCC | 8 | FIFO | 150,000 | 119,566 | 30,434 | 79.7107% | 20.2893% |
| GCC | 8 | LRU | 150,000 | 124,705 | 25,295 | 83.1367% | 16.8633% |
| GCC | 8 | LFU | 150,000 | 88,394 | 61,606 | 58.9293% | 41.0707% |
| GCC | 8 | OPT | 150,000 | 132,366 | 17,634 | 88.2440% | 11.7560% |
| GCC | 8 | GRU-AI | 150,000 | 126,344 | 23,656 | 84.2293% | 15.7707% |
| GCC | 16 | FIFO | 150,000 | 129,201 | 20,799 | 86.1340% | 13.8660% |
| GCC | 16 | LRU | 150,000 | 132,342 | 17,658 | 88.2280% | 11.7720% |
| GCC | 16 | LFU | 150,000 | 103,820 | 46,180 | 69.2133% | 30.7867% |
| GCC | 16 | OPT | 150,000 | 137,878 | 12,122 | 91.9187% | 8.0813% |
| GCC | 16 | GRU-AI | 150,000 | 132,443 | 17,557 | 88.2953% | 11.7047% |
| GCC | 32 | FIFO | 150,000 | 134,858 | 15,142 | 89.9053% | 10.0947% |
| GCC | 32 | LRU | 150,000 | 137,072 | 12,928 | 91.3813% | 8.6187% |
| GCC | 32 | LFU | 150,000 | 118,350 | 31,650 | 78.9000% | 21.1000% |
| GCC | 32 | OPT | 150,000 | 141,481 | 8,519 | 94.3207% | 5.6793% |
| GCC | 32 | GRU-AI | 150,000 | 136,602 | 13,398 | 91.0680% | 8.9320% |
| GCC | 64 | FIFO | 150,000 | 139,219 | 10,781 | 92.8127% | 7.1873% |
| GCC | 64 | LRU | 150,000 | 140,883 | 9,117 | 93.9220% | 6.0780% |
| GCC | 64 | LFU | 150,000 | 130,532 | 19,468 | 87.0213% | 12.9787% |
| GCC | 64 | OPT | 150,000 | 144,130 | 5,870 | 96.0867% | 3.9133% |
| GCC | 64 | GRU-AI | 150,000 | 140,529 | 9,471 | 93.6860% | 6.3140% |
| SWIM | 4 | FIFO | 150,000 | 86,091 | 63,909 | 57.3940% | 42.6060% |
| SWIM | 4 | LRU | 150,000 | 96,899 | 53,101 | 64.5993% | 35.4007% |
| SWIM | 4 | LFU | 150,000 | 93,309 | 56,691 | 62.2060% | 37.7940% |
| SWIM | 4 | OPT | 150,000 | 108,828 | 41,172 | 72.5520% | 27.4480% |
| SWIM | 4 | GRU-AI | 150,000 | 101,476 | 48,524 | 67.6507% | 32.3493% |
| SWIM | 8 | FIFO | 150,000 | 99,477 | 50,523 | 66.3180% | 33.6820% |
| SWIM | 8 | LRU | 150,000 | 106,464 | 43,536 | 70.9760% | 29.0240% |
| SWIM | 8 | LFU | 150,000 | 106,634 | 43,366 | 71.0893% | 28.9107% |
| SWIM | 8 | OPT | 150,000 | 123,734 | 26,266 | 82.4893% | 17.5107% |
| SWIM | 8 | GRU-AI | 150,000 | 116,107 | 33,893 | 77.4047% | 22.5953% |
| SWIM | 16 | FIFO | 150,000 | 116,783 | 33,217 | 77.8553% | 22.1447% |
| SWIM | 16 | LRU | 150,000 | 123,424 | 26,576 | 82.2827% | 17.7173% |
| SWIM | 16 | LFU | 150,000 | 119,027 | 30,973 | 79.3513% | 20.6487% |
| SWIM | 16 | OPT | 150,000 | 137,884 | 12,116 | 91.9227% | 8.0773% |
| SWIM | 16 | GRU-AI | 150,000 | 127,894 | 22,106 | 85.2627% | 14.7373% |
| SWIM | 32 | FIFO | 150,000 | 137,324 | 12,676 | 91.5493% | 8.4507% |
| SWIM | 32 | LRU | 150,000 | 142,496 | 7,504 | 94.9973% | 5.0027% |
| SWIM | 32 | LFU | 150,000 | 131,198 | 18,802 | 87.4653% | 12.5347% |
| SWIM | 32 | OPT | 150,000 | 145,588 | 4,412 | 97.0587% | 2.9413% |
| SWIM | 32 | GRU-AI | 150,000 | 139,871 | 10,129 | 93.2473% | 6.7527% |
| SWIM | 64 | FIFO | 150,000 | 145,452 | 4,548 | 96.9680% | 3.0320% |
| SWIM | 64 | LRU | 150,000 | 146,833 | 3,167 | 97.8887% | 2.1113% |
| SWIM | 64 | LFU | 150,000 | 141,571 | 8,429 | 94.3807% | 5.6193% |
| SWIM | 64 | OPT | 150,000 | 147,912 | 2,088 | 98.6080% | 1.3920% |
| SWIM | 64 | GRU-AI | 150,000 | 145,332 | 4,668 | 96.8880% | 3.1120% |

## Measured improvements and inference latency

| Trace | Frames | vs FIFO | vs LRU | vs LFU | Extra faults vs OPT | OPT gap (pp) | Mean scoring (µs) | p95 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GCC | 4 | +22.52% | +4.45% | +54.36% | 7,184 | 4.789 | 128.70 | 135.75 |
| GCC | 8 | +22.27% | +6.48% | +61.60% | 6,022 | 4.015 | 137.42 | 144.71 |
| GCC | 16 | +15.59% | +0.57% | +61.98% | 5,435 | 3.623 | 154.50 | 162.62 |
| GCC | 32 | +11.52% | -3.64% | +57.67% | 4,879 | 3.253 | 183.35 | 192.12 |
| GCC | 64 | +12.15% | -3.88% | +51.35% | 3,601 | 2.401 | 243.59 | 254.33 |
| SWIM | 4 | +24.07% | +8.62% | +14.41% | 7,352 | 4.901 | 128.89 | 135.54 |
| SWIM | 8 | +32.92% | +22.15% | +21.84% | 7,627 | 5.085 | 136.09 | 143.75 |
| SWIM | 16 | +33.45% | +16.82% | +28.63% | 9,990 | 6.660 | 151.80 | 159.33 |
| SWIM | 32 | +20.09% | -34.98% | +46.13% | 5,717 | 3.811 | 182.28 | 191.26 |
| SWIM | 64 | -2.64% | -47.40% | +44.62% | 2,580 | 1.720 | 241.17 | 252.00 |

Improvement = 100 × (baseline faults − GRU-AI faults) / baseline faults. Positive is better; negative is worse. OPT is the theoretical oracle, and all GRU-AI fault counts exceed it.

Latency is measured per eviction batch on CPU, one thread, including feature construction, model forward, conversion and victim selection. It excludes historical updates on all other accesses. Ten fixed dummy forward warmups were excluded. Exact platform, timings and total scoring time are saved in CSV/JSON.

## What the results show

- GRU-AI beats LRU at 4, 8, and 16 frames for both workloads (six of ten configurations). It loses to LRU at 32 and 64 frames on both.
- GRU-AI beats FIFO in nine of ten configurations; SWIM at 64 frames is worse by 2.64%.
- GRU-AI beats the specified cumulative-frequency LFU variant in all ten configurations.
- The largest LRU gain is 22.15% on SWIM at 8 frames. The worst LRU comparison is SWIM at 64 frames: 47.40% more faults.
- No test-based retraining or hyperparameter selection was performed after these measurements. The negative findings are retained.

## Limitations

Single-seed, within-workload evaluation only; no confidence intervals or cross-program generalization claim. Long-tailed next-use distances produce high raw MAE/RMSE. Training uses regression in log-distance space, which does not directly optimize pairwise eviction ranking or fault counts. Shadow-LRU resident sampling differs from the learned policy’s later resident distribution. This can explain some performance mismatch, but the experiment does not establish a causal explanation.

Other limitations: 16-access context; hash collisions in page embeddings; 100,000-step horizon and feature clipping; ignored censored targets in MAE/RMSE; cold-start partition resets; CPU overhead; cumulative LFU is only one LFU variant. No frontend or dashboard was added.

## Artifacts

See [complete methodology](../../README_PHASE2.md) and [exact created-file inventory](FILES_CREATED.md).

![Algorithm comparison](plots/algorithm_comparison.png)

![Measured improvement](plots/measured_improvement.png)

![Training metrics](plots/training_metrics.png)

![Inference latency](plots/inference_latency.png)
