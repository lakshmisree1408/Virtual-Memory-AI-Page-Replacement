# Original GRU Baseline Snapshot

This directory is an archival snapshot of the verified Original GRU baseline. It is additive documentation; original project files remain in their existing locations.

The baseline compares FIFO, LRU, LFU, OPT, and GRU-AI on the existing GCC and SWIM memory-reference traces. Page size is 4 KB and the verified frame counts are 4, 8, 16, 32, and 64.

OPT is an oracle/theoretical benchmark because it uses future page references. GRU-AI uses only information available up to the current access during evaluation; future test references are not model inputs.

Future models must not overwrite `models/gru_reuse.pt`. Use a separate path such as `models/gru_reuse_v2.pt`, and compare it against this frozen baseline under the same evaluation conditions.

The archived result copies are snapshots only and were copied from existing verified CSVs without recomputation.
