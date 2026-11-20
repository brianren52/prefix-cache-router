| Policy | Rate (req/s) | Runs | Requests | Errors | p50 TTFT (ms) | p50 vs RR | p90 TTFT (ms) | p99 TTFT (ms) | Throughput (req/s) | Hit rate | Uncached tok/req | Imbalance | Pred. overestimate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Round-robin | 1.5 | 1 | 70 | 0 | 160 | +0% | 459 | 793 | 2.00 | 62.0% | 211 | 12.5% | – |
| Prefix-aware (radix) | 1.5 | 1 | 71 | 0 | 74 | -54% | 124 | 526 | 2.03 | 88.2% | 66 | 65.3% | 2.8% |
