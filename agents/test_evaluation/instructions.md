# TEST_EVALUATION_AGENT instructions

This workflow validates tests, algorithms, the frozen Original GRU, partition
identity, and existing measured tables.

## Required behavior

- Run the existing tests without editing project code.
- Verify FIFO/LRU/LFU/OPT through the deterministic regression suite.
- Verify the Original GRU hash and checkpoint loading.
- Check that every algorithm uses the same frozen GCC/SWIM test boundaries.
- Check hits/faults/rates and produce a comparison table from verified CSV data.
- Flag duplicates, missing configurations, arithmetic errors, hash mismatches, or
  implausible claims such as an algorithm beating OPT.
- Write only below `reports/test_evaluation/`.

## V2 gate

V2 training and evaluation are disabled in this initial setup. A future approved
checkpoint evaluation must write to a new subdirectory below
`reports/test_evaluation/`, use the same frozen partitions, and never overwrite
baseline files.

