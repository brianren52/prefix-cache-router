# Phase 0 Results

Checks run before building the router: does prefix caching work on this hardware, are replicas isolated, how much do replicas on one machine interfere, and what latency model should the simulated replica use?

## Setup

| | |
|---|---|
| Machine | Apple M2 (4 performance + 4 efficiency cores), 8 GB unified memory |
| Model | Qwen2.5-0.5B-Instruct, GGUF Q4_K_M |
| Server | llama.cpp `llama-server`, build: _TODO, fill in from `llama-server --version`_ |
| Server flags | `-c 4096 -np 1` (one slot, 4K context), Metal GPU unless noted |
| Request settings | `temperature: 0`, `cache_prompt: true`, `n_predict: 1` for TTFT tests |
| Scripts | [backends/cache_check.py](../backends/cache_check.py), [backends/replica_check.py](../backends/replica_check.py), [backends/launch_replicas.sh](../backends/launch_replicas.sh) |

Each test uses prefixes that start with a unique `[Session N]` header, so a "miss" can't be served from an earlier test's cache.

---

## 1. Prefix caching on one replica

**Test:** send a ~2,300-token prefix plus question A (miss), then the same prefix plus question B (hit). 5 trials.

| | Median time | Tokens computed (`prompt_n`) | Tokens reused (`cache_n`) |
|---|---|---|---|
| Miss | 1,117.6 ms | 2,303 | 3 |
| Hit | 32.7 ms | 9 | 2,296 |

**Result:** 34× faster (97% lower TTFT) on a hit.

**Notes**
- The 3 tokens reused on a "miss" are the shared `[Session` start of each prefix. The server reuses the longest common token prefix, however short.
- A best case: one idle replica, a 99.6% cached prompt. Expect much smaller gains in the routing benchmark.
- **Cold start:** the first long-prompt request after startup was ~2 s instead of ~1.1 s. A short warm-up request (`"Hello"`) wasn't enough, because long prefills use different GPU kernels from short inputs. Fixed by warming up with an untimed long-prompt miss and hit. **Benchmark runs must do the same after every replica restart.**

## 2. Cache isolation between replicas

**Test:** for each replica pair (A, B): send prefix P to A, then P to B, then P to A again. 3 GPU replicas, and repeated with 4 CPU replicas.

| Step | Expected | Observed |
|---|---|---|
| P on B (never saw P) | miss | `cache_n` = 6 (miss) on every pair |
| P on A again | hit | `cache_n` = 2,299 (hit) on every pair |

**Result:** all pairs PASS. Each replica has its own cache, so where a request is routed determines whether it hits.

## 3. Contention between replicas on one machine

**Test:** replica 0 handles a miss alone, then while 1, 2, … other replicas run a miss at the same instant. 3 rounds per level. "Total capacity" = replicas ÷ slowdown, relative to one replica alone.

### GPU replicas (Metal, 3 replicas)

| Concurrent misses | Replica 0 median | Slowdown | Total capacity |
|---|---|---|---|
| 1 | 1,108.6 ms | 1.00× | 1.0× |
| 2 | 2,149.0 ms | 1.94× | 1.0× |
| 3 | 2,178.6 ms (all replicas: 3,189.1 ms) | 1.97× (all: 2.9×) | ~1.0× |

### CPU-only replicas (`-ngl 0 -t 2`, 4 replicas)

| Concurrent misses | Replica 0 median | Slowdown | Total capacity |
|---|---|---|---|
| 1 | 15,599.1 ms | 1.00× | 1.0× (~150 tok/s) |
| 2 | 23,172.3 ms | 1.49× | 1.3× |
| 3 | 32,666.9 ms | 2.09× | 1.4× |
| 4 | 38,087.0 ms | 2.44× | 1.6× (~245 tok/s) |

**Result**
- **GPU replicas take turns on the one GPU.** Total prefill capacity stays at ~2,000 tok/s however many replicas run.
- **CPU replicas run partly in parallel** (1.6× capacity with 4), limited by the mix of performance and efficiency cores and shared memory bandwidth. But a single CPU replica is ~14× slower than the GPU, so 4 CPU replicas together have ~8× *less* capacity than the shared GPU.

**Decision:** use GPU replicas for real-hardware results, and state that they share one GPU. CPU replicas are too slow to benchmark practically (~15 s per miss) and not cleanly independent either. Per-replica independence and scaling come from the simulated replica pool.

**Implications for the benchmark**
- Cache isolation holds, so cache-aware routing still affects hit rate, and every hit frees shared GPU time.
- Per-replica load is a weak signal when all replicas slow down together. Least-loaded routing will likely look worse here than on separate machines. State this when comparing against it.
- Usable request rates are limited by ~2,000 tok/s **total** prefill: with 1–2K-token prompts, roughly 0.5–2 req/s. The rate sweep should cover that range.

## 4. Latency calibration (one GPU replica)

**Test:** `cache_check.py --calibrate`, 3 repetitions per prompt length. Raw data: [calibration_gpu.json](calibration_gpu.json).

| Prompt tokens | Miss (ms) | Prefill tok/s | Cached on hit | Hit (ms) |
|---|---|---|---|---|
| 274 | 128.0 | 2,167 | 270 | 20.3 |
| 520 | 234.0 | 2,241 | 516 | 21.4 |
| 1,021 | 464.0 | 2,215 | 1,017 | 25.0 |
| 2,024 | 965.5 | 2,109 | 2,020 | 25.3 |
| 3,019 | 1,509.4 | 2,010 | 3,015 | 29.8 |

| Output tokens | Context | ms per output token |
|---|---|---|
| 128 | 250 | 8.43 |
| 128 | 3,000 | 8.85 |

### Findings

- **Prefill is superlinear.** Throughput drops from ~2,240 to ~2,010 tok/s by 3K tokens, because attention compares each token with all earlier ones. A straight-line fit (from an earlier version of the script) gave a meaningless negative intercept (−49 ms). A quadratic fits well:

  ```
  miss_ms ≈ 11.7 + 0.4137·n + 2.836e-5·n²      (n = tokens computed; R² = 0.9998)
  ```

- **Hits aren't free, and grow slightly with cached length:** `hit_ms ≈ 19.3 + 0.0043 × cached tokens`, but noisy (R² = 0.66). At 20–30 ms, a few ms of jitter is a large fraction. Only a few ms is computing the new tokens; the rest is likely server-side handling of the long prompt plus the first decode step.
- **Decode** is ~8.4 ms per output token, rising slightly with context: `ms_per_token ≈ 8.39 + 0.000154 × context tokens`.
- **Network overhead is negligible:** client-measured time is within 1–10 ms of the server's own prefill time, so client TTFT is a fair metric.

### Run-to-run variation

An earlier calibration run (same setup) gave miss times within ~1% up to 2K tokens, but 1,592 ms at 3K (5% higher) and a 40.0 ms hit at 3K (vs. 29.8 ms). Its quadratic coefficients differed noticeably (`23 + 0.378·n + 4.7e-5·n²`) while predicting nearly the same curve: with 5 lengths, the linear and quadratic terms trade off, so **individual coefficients aren't meaningful, only the fitted curve is.** Hit-cost differences don't affect routing comparisons, since hits (~20–30 ms) are small next to misses (100–1,500 ms).

### Simulator latency model

With s = cached tokens, u = uncached tokens, e = s + u:

```
ttft_ms   ≈ hit_base + hit_per_cached·s + prefill_linear·u + prefill_quad·(e² − s²)
decode_ms ≈ output_tokens × (decode_base + decode_per_context·e)
```

Parameters are written to the `model` section of the calibration JSON by `cache_check.py --calibrate --out ...`. The simulated replica should load them from there rather than hard-coding them. **Validate the simulator** by running `replica_check.py` against 3–4 simulated replicas and comparing with sections 2–3.

---

## Open items

- [ ] Record the llama.cpp build in the Setup table
- [ ] Build the simulated replica and validate it against these results
