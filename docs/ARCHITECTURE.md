# System architecture

```mermaid
flowchart TD
    subgraph Data[Data pipeline]
      GCC[GCC trace: hex address + R/W]
      SWIM[SWIM trace: hex address + R/W]
      PRE[Strict parser and 4 KB conversion]
      PAGES[Chronological virtual page sequence]
      GCC --> PRE
      SWIM --> PRE
      PRE --> PAGES
    end

    subgraph Training[Offline GRU training]
      SPLIT[Per-workload chronological split<br/>70% train · 15% validation · 15% test]
      FEAT[Causal historical feature builder<br/>16-access sequence · recency · frequency<br/>previous reuse · operation · residency]
      TARGET[next_use_distance target<br/>never an inference feature]
      FIT[GRU regression training<br/>validation checkpoint selection]
      CKPT[Accepted Original GRU checkpoint]
      PAGES --> SPLIT
      SPLIT --> FEAT
      SPLIT --> TARGET
      FEAT --> FIT
      TARGET -. target only .-> FIT
      FIT --> CKPT
    end

    subgraph Runtime[Online page-replacement simulation]
      SIM[Simulator with empty initial frames]
      FIFO[FIFO]
      LRU[LRU]
      LFU[LFU]
      OPT[OPT offline oracle]
      GRU[GRU-AI online policy]
      HIST[Historical state available now]
      PAGES --> SIM
      SIM --> FIFO
      SIM --> LRU
      SIM --> LFU
      SIM --> OPT
      SIM --> GRU
      CKPT --> GRU
      HIST --> GRU
      FUTURE[Future references] -. permitted only here .-> OPT
    end

    FIFO --> EVAL[Hits · faults · rates · improvements · latency]
    LRU --> EVAL
    LFU --> EVAL
    OPT --> EVAL
    GRU --> EVAL
    EVAL --> DASH[Streamlit dashboard and RAM walkthrough]
```

## Causality boundary

OPT intentionally scans the remaining sequence and is reported only as a theoretical oracle. GRU-AI receives the current page/operation and accumulated `History` state. Its online policy does not import target generation or oracle helpers. `next_use_distance` and censored bounds remain offline labels.

## Runtime GRU decision

```mermaid
sequenceDiagram
    participant T as Trace stream
    participant H as Causal History
    participant C as Resident frames
    participant G as Original GRU
    T->>H: current page and R/W
    H->>H: update recency/frequency/window/sequence
    alt hit
        C-->>T: page hit; no model scoring
    else fault with free frame
        C->>C: load page; no eviction inference
    else fault with full frames
        H->>G: 16-event sequence + each resident's features
        G-->>C: predicted next-use distance per resident
        C->>C: evict maximum prediction and load requested page
    end
```
