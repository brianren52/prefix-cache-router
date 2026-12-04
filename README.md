# Prefix-Cache-Aware Router for LLM Inference

A routing proxy that sits in front of several LLM inference replicas (llama.cpp `llama-server`) and sends each request to the replica most likely to already hold its prompt prefix in KV cache, while still balancing load.

On a multi-turn chat benchmark against 4 llama.cpp replicas, it **halved median time-to-first-token at moderate load** compared with round-robin. At 2.5 req/s, where round-robin saturates, it cut **median TTFT by 90% and p99 by 84%**, and served **3.7× as many requests within a 500 ms TTFT target**.

![Median and p99 time to first token vs. request rate](results/main/ttft.png)

## Why

Inference servers keep the key/value (KV) cache of prompts they've already processed. If a new request starts with the same tokens as an earlier one, such as a shared system prompt or the earlier turns of the same chat, the server reuses that work and skips most of the prefill, the expensive step before the first token.

A standard load balancer ignores this. In a multi-turn chat, turn 1 goes to replica A, turn 2 to replica B, turn 3 to replica C, and each one recomputes the whole conversation. On this setup, a 2,000-token prompt takes **~1,000 ms** to prefill from scratch and **~30 ms** on a replica that has it cached ([Phase 0 results](docs/phase0_results.md)).

## How it works

```mermaid
flowchart LR
    C[Load generator] --> R
    subgraph R[Router]
        L[Look up prompt in radix tree] --> S["Score replicas:<br/>cached fraction − λ · in-flight"]
        S --> P[Pick best under load cap]
        P --> U[Record prompt, then prompt + reply]
    end
    R --> A[llama-server 1]
    R --> B[llama-server 2]
    R --> D[llama-server 3]
    R --> E[llama-server 4]
```

1. **Prefix index.** A radix tree over prompt text records which replicas have (probably) cached which prefixes. One walk down the tree gives the matched length for every replica. Each replica's cache is modeled as an LRU list sized from the server's `--cache-ram`, so the tree forgets prefixes the replica has likely evicted.
2. **Scoring.** For each replica: `score = matched_chars / prompt_chars − λ × in_flight`. Matches under 200 characters count as zero, so a short shared header doesn't attract requests.
3. **Bounded loads.** No replica may exceed (1 + ε) × the average load ([Mirrokni et al., 2017](https://arxiv.org/abs/1608.01350)), with a floor equal to its slot count, so replicas with free slots are never excluded.
4. **Learning from replies.** After a response streams back, the router records prompt + reply, because that's exactly what the next turn of the conversation will start with.

The router is an `aiohttp` proxy that streams responses through chunk by chunk and adds `X-Replica` and `X-Predicted-Match` headers, so the benchmark can compare the router's predictions with what the server actually reused.

### Policies

| Policy | Description |
|---|---|
| `round_robin` | Baseline: cycle through replicas |
| `least_loaded` | Baseline: fewest in-flight requests (ties: least pending work, then random) |
| `prefix_radix` | Radix-tree prefix matching with load-penalized scoring and bounded loads (defaults: λ = 0.25, ε = 0.25, cap floor = 4) |

## Results

**Setup:** 4 `llama-server` replicas of Qwen2.5-0.5B-Instruct (Q4_K_M), each with 4 slots, 16K context and a 256 MiB RAM prompt cache, on one Apple M2 (8 GB). Workload: 400 multi-turn chat sessions (4–8 turns each, 4 system prompts with Zipf popularity, about 45% of each prompt being the system prompt), Poisson session arrivals, 32 output tokens per reply. Each run lasts 180 s with a 30 s warm-up excluded. Replicas and router restart before every run. Full table: [results/main/summary.md](results/main/summary.md).

| Rate | Policy | p50 TTFT | p99 TTFT | Goodput (TTFT < 500 ms) | Hit rate | Uncached tokens / req |
|---|---|---|---|---|---|---|
| 1.0 req/s | Round-robin | 143 ms | 656 ms | 0.75 req/s | 59% | 221 |
| | Least-loaded | 117 ms | 486 ms | 0.77 req/s | 65% | 192 |
| | **Prefix-aware** | **67 ms (−53%)** | **334 ms** | 0.78 req/s | **85%** | **83** |
| 2.0 req/s | Round-robin | 175 ms | 730 ms | 1.98 req/s | 63% | 199 |
| | Least-loaded | 167 ms | 1,015 ms | 1.91 req/s | 63% | 197 |
| | **Prefix-aware** | **85 ms (−51%)** | 1,417 ms ⚠️ | 1.95 req/s | **80%** | **105** |
| 2.5 req/s | Round-robin | 934 ms | 5,857 ms | 0.63 req/s | 59% | 218 |
| | Least-loaded | 994 ms | 4,605 ms | 0.57 req/s | 61% | 210 |
| | **Prefix-aware** | **96 ms (−90%)** | **937 ms (−84%)** | **2.32 req/s (3.7×)** | **80%** | **108** |
| 3.0 req/s | Round-robin | 1,659 ms | 7,704 ms | 0.40 req/s | 62% | 197 |
| | Least-loaded | 2,137 ms | 6,447 ms | 0.38 req/s | 62% | 197 |
| | **Prefix-aware** | **622 ms (−63%)** | **4,371 ms** | **1.13 req/s (2.8×)** | **75%** | **134** |

![Throughput and goodput vs. request rate](results/main/throughput.png)
![KV-cache hit rate and prefill work per request](results/main/cache.png)

### Findings

- **Cache-aware routing roughly halves prefill work per request** (~200 → ~80–135 uncached tokens) and raises the hit rate from ~60% to 75–85%.
- **The gain grows with load.** Less prefill per request means lower utilization at the same request rate, and latency rises steeply near saturation. Round-robin saturates between 2 and 2.5 req/s; the prefix-aware router holds a ~100 ms median at 2.5 req/s.
- **Throughput alone hides the difference.** In an open-loop test every request eventually finishes, so completed req/s is the same for all policies. Goodput (requests meeting a 500 ms TTFT target) shows it: 2.32 vs. 0.63 req/s at 2.5 req/s.
- **Round-robin's 60% hit rate is not zero.** llama.cpp's RAM prompt cache lets every replica keep the shared system prompts, so the router's advantage comes from keeping each conversation's history on one replica.
- **Least-loaded doesn't help on this setup.** All replicas share one GPU, so per-replica load says little about how fast a request will be served.

### Limitations

- **One run per configuration.** Tail percentiles (p99 of ~300–400 requests) are noisy. The prefix-aware p99 at 2.0 req/s (⚠️) is worse than round-robin's. Its slowest requests cluster in two bursts and hit replicas whose cache the router overestimated. Repeated runs are needed to tell whether this is noise or a real weakness.
- **The replicas share one GPU.** Total capacity is the same with 1 or 4 replicas ([Phase 0 results](docs/phase0_results.md#3-contention-between-replicas-on-one-machine)), so this tests cache locality, not independent machines.
- **The router's view of each cache goes stale.** At higher load, 15–17% of requests got >100 tokens less cache than the router predicted, because replicas evict silently.
- **Load imbalance is high** (up to ~170% at light load, measured as busiest replica's prefill work vs. the average). Keeping conversations together concentrates work. On a shared GPU this didn't hurt latency, but it would on independent machines.
- **Small model, short replies.** With 32-token replies, prefill is a large share of each request. Longer replies make decode dominate, which shrinks throughput gains (though not TTFT gains).

## Lessons from debugging

- **Load must be measured relative to capacity.** The first version treated every in-flight request as queued (λ = 1, a load cap of ~2). With 4 slots per replica, that moved conversations mid-chat to replicas that had never seen their system prompt, turning cache hits into full misses. Capping at the slot count and using λ ≈ 1/slots cut prefix-aware p90 from 434 ms to 124 ms.
- **Restoring from RAM cache isn't free.** A hit from a replica's active slot took ~30 ms; restoring the same 2,000-token prefix from `--cache-ram` took 300–600 ms. That's why each replica uses 4 slots.
- **Benchmarks must start cold.** Replicas left running between runs served "misses" from the previous run's cache, so the runner restarts replicas and the router before every run.

## Quickstart

Requires macOS or Linux, Python 3.12+, and [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp`).

```bash
# Environment and model
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p models && curl -L -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Workload trace (reproducible from its seed)
python3 workload/generate.py

# Full experiment: every policy x rate, restarting replicas and router each run (~45 min)
caffeinate -i .venv/bin/python -m bench.run_experiment --name main --rates 1,2,2.5,3
# -> results/raw/main/*.csv (per-request logs), results/main/ (summary table + charts)
```

Running the pieces by hand:

```bash
SLOTS=4 CTX=16384 EXTRA_ARGS="--cache-ram 256" backends/launch_replicas.sh start 4
.venv/bin/python -m router.server --policy prefix_radix --num-replicas 4 --cache-ram-mib 256
.venv/bin/python -m bench.loadgen --req-rate 2 --out results/raw/manual/prefix_radix_r2.csv
.venv/bin/python analysis/summarize.py results/raw/manual
backends/launch_replicas.sh stop
```

## Repository layout

```
router/
  server.py           aiohttp routing proxy (streaming, /stats, /health)
  policies.py         round-robin, least-loaded, prefix-aware (radix) policies
  radix.py            radix tree of cached prefixes per replica, with LRU capacity
backends/
  launch_replicas.sh  start/stop/status for N llama-server replicas
  cache_check.py      single-replica cache hit/miss check and latency calibration
  replica_check.py    cache isolation and shared-hardware contention checks
workload/
  generate.py         multi-turn chat trace generator (seeded)
  traces/chat.json    the trace used for the results above
bench/
  loadgen.py          open-loop session replay; logs per-request TTFT and cache stats
  run_experiment.py   runs every policy x rate from a clean state; resumable
analysis/
  summarize.py        summary table and charts from per-request logs
docs/
  concepts.md         background: KV cache, prefix caching, radix trees, queueing, benchmarking
  phase0_results.md   setup checks, contention measurements, latency calibration
results/main/         summary and charts for the results above
```

## Roadmap

- [x] **Phase 0, setup:** multiple llama.cpp replicas; prefix-cache speedup, cache isolation and GPU contention measured; latency calibrated
- [x] **Phase 1, router core:** streaming proxy; round-robin and least-loaded policies
- [x] **Phase 2, prefix-aware routing:** radix-tree policy with load-penalized scoring, bounded loads and cache-capacity expiry
- [x] **Phase 3, benchmark:** workload generator, open-loop load generator, resumable rate sweeps
- [x] **Phase 4, analysis:** TTFT, goodput, hit rate and imbalance vs. load
- [ ] Repeated runs (`--repeats 3`) to firm up tail latencies
- [ ] Independent replicas on separate GPUs (cloud run)
- [ ] Consistent-hashing variant (`prefix_hash`) with bounded loads, compared against the radix tree
- [ ] Reduce stale cache predictions (e.g. learn from the `cache_n` each response reports)
- [ ] Calibrated simulated replicas, validated against real runs, to study scaling to 32 replicas
- [ ] Sensitivity to λ, cache size and reply length

## References

- [SGLang](https://github.com/sgl-project/sglang): RadixAttention and cache-aware routing
- [vLLM](https://github.com/vllm-project/vllm): automatic prefix caching
- [llama.cpp](https://github.com/ggml-org/llama.cpp): `llama-server` prompt caching
- Mirrokni, Thorup, Zadimoghaddam, [Consistent Hashing with Bounded Loads](https://arxiv.org/abs/1608.01350) (2017)
