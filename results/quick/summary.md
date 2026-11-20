| Policy | Rate (req/s) | Runs | Requests | Errors | p50 TTFT (ms) | p50 vs RR | p90 TTFT (ms) | p99 TTFT (ms) | Throughput (req/s) | Hit rate | Uncached tok/req | Imbalance | Pred. overestimate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Round-robin | 1.5 | 1 | 69 | 0 | 182 | +0% | 350 | 567 | 1.97 | 62.3% | 209 | 23.8% | – |
| Prefix-aware (radix) | 1.5 | 1 | 71 | 0 | 80 | -56% | 434 | 771 | 2.03 | 78.1% | 123 | 50.7% | 2.8% |
