# Next experiment: Original GRU Error Diagnosis

This document records a future plan only. No diagnostic system is implemented in this snapshot task.

For each causal GRU-AI eviction event, the eventual offline diagnostic should record: dataset, frame count, reference/access step, requested page, resident pages, GRU predicted reuse information, GRU-selected victim, OPT-selected victim, actual next-use information where available for offline analysis, whether the victims match, hit/page-fault outcome, and cumulative page faults.

Actual future next-use information is permitted only for offline diagnostic analysis and OPT ground truth. It must never be supplied to GRU inference inputs. This preserves the no-future-information guarantee.
