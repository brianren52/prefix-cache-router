| Policy | Rate (req/s) | Runs | Requests | Errors | p50 TTFT (ms) | p50 vs RR | p90 TTFT (ms) | p99 TTFT (ms) | Throughput (req/s) | Hit rate | Uncached tok/req | Imbalance | Pred. overestimate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Round-robin | 1.5 | 1 | 75 | 0 | 168 | +0% | 413 | 895 | 1.67 | 65.0% | 207 | 9.7% | – |
| Prefix-aware (radix) | 1.5 | 1 | 75 | 0 | 96 | -43% | 356 | 850 | 1.67 | 78.9% | 125 | 24.1% | 6.7% |
