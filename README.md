# Prefix-Cache-Aware Router for LLM Inference

A routing proxy that sits in front of multiple LLM inference replicas (llama.cpp / vLLM) and sends each request to the replica most likely to already hold its prompt prefix in KV cache — while still balancing load.

> **Status:** early development. Results below are placeholders until benchmarks are run.

## Why

Inference servers cache the key/value (KV) state for prompts they've already processed. If a new request shares a prefix with an earlier one (a common system prompt, or the earlier turns of the same chat), the server skips most of the expensive prefill step and returns the first token much faster.

A naive load balancer (round-robin, least-loaded) ignores this. Turn 1 of a conversation goes to replica A, turn 2 to replica B, turn 3 to replica C — and each one recomputes the whole history from scratch.

This project builds a router that:

1. **Tracks which replica probably holds which prefixes**, using a radix tree over tokens (and, as a comparison, consistent hashing over prefix-block hashes).
2. **Scores replicas by cache affinity versus load**, so popular prefixes don't pile onto a single hot replica.
3. **Measures the effect** on time-to-first-token (TTFT) and throughput against round-robin and least-loaded baselines, on a realistic multi-turn chat workload.

## Approach

### Routing policies

| Policy | Description |
|---|---|
| `round_robin` | Baseline. Cycle through replicas. |
| `least_loaded` | Baseline. Pick the replica with the fewest in-flight requests. |
| `prefix_radix` | Radix tree mapping token prefixes → replicas. Score = matched prefix length − λ · queue depth, with a load-imbalance fallback. |
| `prefix_hash` | Split prompts into fixed-size blocks, hash each block chained with its predecessors, and map hashes to replicas via a consistent-hash ring. |

The router's view of each replica's cache is approximate (replicas evict silently), so entries expire by age / estimated cache capacity.

### Backends

- **Real:** multiple `llama-server` (llama.cpp) processes with prompt caching enabled, running a small model (e.g. Qwen2.5-0.5B-Instruct, GGUF).
- **Simulated:** a fake replica whose latency is modeled from uncached prompt tokens, used to test routing at larger replica counts than one machine can host.

### Workload

A trace generator producing multi-turn chat sessions that share a small set of long system prompts, with Poisson arrivals and configurable turn counts, prompt lengths, and request rate.

### Metrics

- TTFT (p50, p99)
- Throughput (requests/s, tokens/s)
- KV-cache hit rate (prefix tokens reused / total prompt tokens)
- Load imbalance across replicas

## Repository layout (planned)

```
router/      proxy server and routing policies
backends/    llama.cpp launch scripts, simulated replica
workload/    session/trace generator
bench/       load generator, metrics collection, sweep runner
analysis/    plotting and result analysis
```

## Roadmap

- [ ] **Phase 0 — Setup:** launch multiple llama.cpp replicas; confirm prefix-cache TTFT speedup manually; build simulated replica
- [ ] **Phase 1 — Router core:** async OpenAI-compatible proxy with streaming; round-robin and least-loaded policies
- [ ] **Phase 2 — Prefix-aware routing:** radix-tree policy with load-penalized scoring; consistent-hashing variant; cache-state expiry
- [ ] **Phase 3 — Benchmark:** workload generator, load generator, rate sweeps across policies
- [ ] **Phase 4 — Analysis:** TTFT vs. load curves, tail latency, λ sensitivity, ablations

## Results

_TBD — will be filled in from benchmark runs._

| Policy | p50 TTFT | p99 TTFT | Throughput | Cache hit rate | Load imbalance |
|---|---|---|---|---|---|
| round_robin | – | – | – | – | – |
| least_loaded | – | – | – | – | – |
| prefix_radix | – | – | – | – | – |
| prefix_hash | – | – | – | – | – |

## References

- [SGLang](https://github.com/sgl-project/sglang): RadixAttention and cache-aware routing
- [vLLM](https://github.com/vllm-project/vllm): automatic prefix caching
- [llama.cpp](https://github.com/ggml-org/llama.cpp): `llama-server` prompt caching
