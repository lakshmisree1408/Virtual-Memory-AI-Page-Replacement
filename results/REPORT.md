# Dataset inspection and traditional page-replacement baselines

Both entire million-reference traces are evaluated. These are full-trace results, not the test-partition results from the earlier model experiment. No GRU is implemented or used in this project.

## Exact source format

Each original record is eight ASCII hexadecimal address digits, one space, uppercase `R` (read) or `W` (write), and an LF newline. Each complete line occupies 11 bytes. There are no headers, timestamps, or page IDs. The address is parsed in base 16.

Conversion: `page_number = int(address, 16) // 4096`. Processed step numbers start at 1 and preserve every access in original order. Original traces are unchanged.

## Dataset statistics

| Trace | Memory accesses | Reads | Writes | Unique addresses | Unique pages |
|---|---:|---:|---:|---:|---:|
| GCC | 1,000,000 | 892,816 | 107,184 | 37,697 | 2,852 |
| SWIM | 1,000,000 | 932,830 | 67,170 | 93,694 | 2,543 |

## Processed examples

**GCC**

| Step | Hex address | Decimal address | Page number | Operation |
|---:|---|---:|---:|---|
| 1 | 0x0041f7a0 | 4323232 | 1055 | R |
| 2 | 0x13f5e2c0 | 334881472 | 81758 | R |
| 3 | 0x05e78900 | 99059968 | 24184 | R |

**SWIM**

| Step | Hex address | Decimal address | Page number | Operation |
|---:|---|---:|---:|---|
| 1 | 0x190a7c20 | 420117536 | 102567 | R |
| 2 | 0x3856bbe0 | 945208288 | 230763 | W |
| 3 | 0x190afc20 | 420150304 | 102575 | R |

## Measured comparisons

| Trace | Frames | Algorithm | Hits | Faults | Hit rate | Fault rate |
|---|---:|---|---:|---:|---:|---:|
| GCC | 4 | FIFO | 697,140 | 302,860 | 69.7140% | 30.2860% |
| GCC | 4 | LRU | 756,191 | 243,809 | 75.6191% | 24.3809% |
| GCC | 4 | LFU | 528,702 | 471,298 | 52.8702% | 47.1298% |
| GCC | 4 | OPT | 814,246 | 185,754 | 81.4246% | 18.5754% |
| GCC | 8 | FIFO | 794,632 | 205,368 | 79.4632% | 20.5368% |
| GCC | 8 | LRU | 828,814 | 171,186 | 82.8814% | 17.1186% |
| GCC | 8 | LFU | 624,614 | 375,386 | 62.4614% | 37.5386% |
| GCC | 8 | OPT | 881,520 | 118,480 | 88.1520% | 11.8480% |
| GCC | 16 | FIFO | 861,461 | 138,539 | 86.1461% | 13.8539% |
| GCC | 16 | LRU | 883,396 | 116,604 | 88.3396% | 11.6604% |
| GCC | 16 | LFU | 708,310 | 291,690 | 70.8310% | 29.1690% |
| GCC | 16 | OPT | 919,693 | 80,307 | 91.9693% | 8.0307% |
| GCC | 32 | FIFO | 901,933 | 98,067 | 90.1933% | 9.8067% |
| GCC | 32 | LRU | 915,599 | 84,401 | 91.5599% | 8.4401% |
| GCC | 32 | LFU | 784,140 | 215,860 | 78.4140% | 21.5860% |
| GCC | 32 | OPT | 944,198 | 55,802 | 94.4198% | 5.5802% |
| GCC | 64 | FIFO | 929,685 | 70,315 | 92.9685% | 7.0315% |
| GCC | 64 | LRU | 940,911 | 59,089 | 94.0911% | 5.9089% |
| GCC | 64 | LFU | 851,887 | 148,113 | 85.1887% | 14.8113% |
| GCC | 64 | OPT | 961,950 | 38,050 | 96.1950% | 3.8050% |
| SWIM | 4 | FIFO | 580,491 | 419,509 | 58.0491% | 41.9509% |
| SWIM | 4 | LRU | 653,064 | 346,936 | 65.3064% | 34.6936% |
| SWIM | 4 | LFU | 621,143 | 378,857 | 62.1143% | 37.8857% |
| SWIM | 4 | OPT | 729,954 | 270,046 | 72.9954% | 27.0046% |
| SWIM | 8 | FIFO | 669,107 | 330,893 | 66.9107% | 33.0893% |
| SWIM | 8 | LRU | 714,625 | 285,375 | 71.4625% | 28.5375% |
| SWIM | 8 | LFU | 719,374 | 280,626 | 71.9374% | 28.0626% |
| SWIM | 8 | OPT | 828,756 | 171,244 | 82.8756% | 17.1244% |
| SWIM | 16 | FIFO | 785,705 | 214,295 | 78.5705% | 21.4295% |
| SWIM | 16 | LRU | 828,039 | 171,961 | 82.8039% | 17.1961% |
| SWIM | 16 | LFU | 762,202 | 237,798 | 76.2202% | 23.7798% |
| SWIM | 16 | OPT | 921,688 | 78,312 | 92.1688% | 7.8312% |
| SWIM | 32 | FIFO | 918,362 | 81,638 | 91.8362% | 8.1638% |
| SWIM | 32 | LRU | 951,746 | 48,254 | 95.1746% | 4.8254% |
| SWIM | 32 | LFU | 798,461 | 201,539 | 79.8461% | 20.1539% |
| SWIM | 32 | OPT | 971,174 | 28,826 | 97.1174% | 2.8826% |
| SWIM | 64 | FIFO | 969,578 | 30,422 | 96.9578% | 3.0422% |
| SWIM | 64 | LRU | 978,344 | 21,656 | 97.8344% | 2.1656% |
| SWIM | 64 | LFU | 856,601 | 143,399 | 85.6601% | 14.3399% |
| SWIM | 64 | OPT | 985,711 | 14,289 | 98.5711% | 1.4289% |

## Definitions and verification

- All runs use equal-size pages, initially empty caches, allocation on every fault, and no bypass or prefetch.
- FIFO evicts oldest insertion; hits do not reorder. LRU evicts oldest last access.
- LFU uses cumulative reference counts across the complete run, retained across eviction, with an LRU tie-break. Other LFU variants can give different results.
- OPT evicts the resident page with the farthest next access; pages never used again have infinite priority. It is an offline theoretical oracle.
- Hits + faults = total accesses. Rates in CSV are fractions, computed using total accesses. R and W both count as requests; writeback costs are outside this comparison.
- All processed rows are re-read and checked against the page-size formula and consecutive step numbering before simulation.
- Source SHA-256 hashes are checked before and after processing and simulation. See `preprocessing_manifest.json`.
- Oracle lower bounds are checked for every frame count. The test suite independently checks OPT with exhaustive small examples.

Completed in 14.654 seconds on this machine.
