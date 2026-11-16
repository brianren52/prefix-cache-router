# Concepts & Theory

Background you need before building the router. Read top to bottom. Each section builds on the previous one.

1. [How LLM inference works](#1-how-llm-inference-works)
2. [The KV cache](#2-the-kv-cache)
3. [Prefix caching](#3-prefix-caching)
4. [Metrics](#4-metrics)
5. [Load balancing](#5-load-balancing)
6. [Data structures for prefix tracking](#6-data-structures-for-prefix-tracking)
7. [Router design: putting it together](#7-router-design-putting-it-together)
8. [Queueing theory you actually need](#8-queueing-theory-you-actually-need)
9. [Benchmarking methodology](#9-benchmarking-methodology)
10. [Related systems](#10-related-systems)
11. [Glossary](#11-glossary)

---

## 1. How LLM inference works

### Tokens

Models don't see characters. They see **tokens**: integer IDs for chunks of text, produced by a **tokenizer**. Roughly, 1 token ≈ ¾ of an English word.

```
"The cat sat"  →  tokenizer  →  [791, 8415, 7731]
```

Prefix caching works on **token** prefixes, not character prefixes. Two prompts that look the same can tokenize differently at the boundary. This matters later.

### Autoregressive generation

An LLM predicts **one token at a time**. Each new token is appended to the input, and the model runs again.

```
input:  [The cat sat]            → predicts "on"
input:  [The cat sat on]         → predicts "the"
input:  [The cat sat on the]     → predicts "mat"
...until an end-of-sequence token or a max length
```

### Prefill vs. decode

A request goes through two distinct phases:

```
One request's lifetime
──────────────────────────────────────────────────────────────────▶ time

 request                        first token                      last token
 sent                           arrives                          arrives
  │                                 │                                 │
  ├───────────┬─────────────────────┼─────┬─────┬─────┬─────┬─────────┤
  │ queue     │      PREFILL        │ tok │ tok │ tok │ tok │   ...   │
  │ wait      │ (whole prompt,      │  1  │  2  │  3  │  4  │         │
  │           │  in parallel)       │     │     │     │     │         │
  └───────────┴─────────────────────┴─────┴─────┴─────┴─────┴─────────┘
  ◀──────────── TTFT ──────────────▶◀──────────── DECODE ────────────▶
  ◀─────────────────────────── end-to-end latency ───────────────────▶
```

| Phase | What happens | Cost | Bottleneck |
|---|---|---|---|
| **Prefill** | Process all prompt tokens at once, building the KV cache | Grows with prompt length (roughly linearly for short prompts, worse for very long ones) | Compute (matrix multiplies) |
| **Decode** | Generate output tokens one by one | Grows with output length | Memory bandwidth (reading weights + KV cache every step) |

**Key point for this project:** time-to-first-token is dominated by queue wait + prefill. Prefix caching removes most of the prefill. Routing removes some of the queue wait. Your router attacks both.

---

## 2. The KV cache

### What K and V are

Inside each transformer layer, **attention** lets every token look at every earlier token. For each token, the layer computes three vectors:

- **Q (query):** "what am I looking for?"
- **K (key):** "what do I contain?"
- **V (value):** "what information do I pass along?"

Token *i* attends to tokens 0…*i* by comparing its Q against their Ks, then taking a weighted sum of their Vs.

### Why cache them

The K and V for token 5 **never change** once computed, because tokens only look backward (causal attention). So instead of recomputing them for every new token, the server stores them: the **KV cache**.

```
Without cache: generating token 101 recomputes K,V for tokens 0–100   ✗ wasteful
With cache:    generating token 101 computes K,V for token 101 only,
               reads 0–100 from memory                                 ✓
```

### How big it is

```
KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_value
```

Example, **Qwen2.5-0.5B** (24 layers, 2 KV heads via GQA, head_dim 64, fp16 = 2 bytes). Check the model's `config.json` to confirm.

```
2 × 24 × 2 × 64 × 2 = 12,288 bytes ≈ 12 KB per token
4,096-token context  ≈ 48 MB
```

Bigger models are far larger. A 70B model is on the order of hundreds of KB per token. Cache memory is finite, so servers must **evict** old entries. Your router never sees evictions directly, which is why its view of each replica's cache is only ever an estimate.

---

## 3. Prefix caching

### The idea

The KV cache normally lives only as long as one request. **Prefix caching** keeps it around after the request finishes. If a later request starts with the **exact same tokens**, the server reuses those K/V values and only prefills the new suffix.

```
Request 1:  [SYSTEM PROMPT ............][user: hi]
             └──── computed, kept ─────┘

Request 2:  [SYSTEM PROMPT ............][user: hi][asst: hello][user: what's 2+2?]
             └──── reused (cache hit) ────────────┘└──── computed ────────────────┘
```

### Why it must be a *prefix*

Token *i*'s K/V depend on **every token before it**. Change one early token and everything after it is different. So only the **longest common prefix** can be reused, never a matching chunk in the middle.

```
A: [S S S S X Y Z]
B: [S S S S X Q R]   → reusable: first 5 tokens
C: [Q S S S X Y Z]   → reusable: 0 tokens (differs at position 0)
```

### Why chat is a perfect fit

Multi-turn chat resends the **entire conversation** every turn:

```
turn 1 prompt: [system][u1]
turn 2 prompt: [system][u1][a1][u2]
turn 3 prompt: [system][u1][a1][u2][a2][u3]
```

Each turn's prompt is a strict extension of the previous one. If turn 3 lands on the replica that served turn 2, almost the whole prompt is a cache hit.

### How the servers implement it

| Server | Mechanism |
|---|---|
| **vLLM** | *Automatic Prefix Caching.* KV cache is split into fixed-size **blocks** (e.g. 16 tokens, via PagedAttention). Each block is identified by a hash of its tokens **plus** the hash of the previous block, so a block hash identifies a whole prefix. Blocks are evicted LRU. |
| **SGLang** | *RadixAttention.* Keeps cached prefixes in a **radix tree** on the GPU, with LRU eviction of leaves. |
| **llama.cpp** (`llama-server`) | The server has a fixed number of **slots** (`--parallel` / `-np`), each holding one sequence's context. With `cache_prompt: true`, a new request reuses the longest common prefix with whatever that slot last held. The context size is split across slots. Newer versions add extra prompt caching in host RAM. Check your version's docs. |

**Implication for llama.cpp:** with few slots per replica, each replica only "remembers" a handful of recent conversations. Eviction is aggressive, so the router's predictions will often be stale. Keep this in mind when interpreting results.

---

## 4. Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| **TTFT** (time to first token) | Request sent → first output token received | What a user feels as "responsiveness". The main metric here. |
| **TPOT / ITL** (time per output token / inter-token latency) | Average gap between output tokens | Streaming smoothness. Mostly unaffected by routing. |
| **E2E latency** | Request sent → last token received | TTFT + (output tokens × TPOT) |
| **Throughput** | Requests/s or tokens/s completed | Capacity of the whole system |
| **Goodput** | Throughput counting only requests that met a latency target (e.g. TTFT < 500 ms) | Combines speed and capacity into one honest number |
| **Cache hit rate** | Σ cached prompt tokens ÷ Σ total prompt tokens | Direct measure of whether routing preserved locality |
| **Load imbalance** | (busiest replica's load ÷ average load) − 1 | 0 = perfectly even. Shows whether cache affinity created hotspots. |

### Percentiles

- **p50 (median):** half of requests were faster than this.
- **p99:** 99% were faster, so this is the slowest 1%.

Averages hide tail behavior. A router that sends every popular prefix to one replica can improve p50 while making p99 much worse. **Always report both.**

---

## 5. Load balancing

### Classic policies

| Policy | How | Strength | Weakness |
|---|---|---|---|
| **Round-robin** | Cycle A → B → C → A … | Simple, stateless, even request *counts* | Ignores request size and cache contents |
| **Random** | Pick uniformly at random | Stateless | Same as round-robin, plus random clumping |
| **Least-loaded** | Pick replica with fewest in-flight requests (or queued tokens) | Adapts to slow requests | Ignores cache. Needs load info. |
| **Power of two choices** | Pick 2 replicas at random, send to the less loaded one | Nearly as good as least-loaded, with much less coordination | Ignores cache |
| **Sticky sessions** | Same session ID → same replica | Great cache locality | Ignores load. Breaks if a replica dies. Needs session IDs. |

**Power of two choices** is a famous result: checking just 2 random options instead of 1 reduces the worst-case load *exponentially*. It's a good cheap fallback inside your router.

### The core tension

```mermaid
flowchart LR
    A[Cache affinity<br/>send to replica with<br/>longest cached prefix] <-->|trade-off| B[Load balance<br/>send to least<br/>busy replica]
    A --> A1[✓ less prefill<br/>✗ hotspots]
    B --> B1[✓ short queues<br/>✗ cache misses]
```

Pure affinity: every request sharing a popular system prompt piles onto one replica, so its queue explodes. Pure load balancing: caches are wasted. **Your router's job is to sit between these.**

---

## 6. Data structures for prefix tracking

### Trie

A tree where each edge is one token. A path from the root spells out a prefix.

```
root
 └─ "You"
     └─ "are"
         └─ "a"
             ├─ "helpful" ── "assistant"   (replicas: A, B)
             └─ "pirate"                    (replicas: C)
```

Simple, but one node per token wastes memory on long prompts.

### Radix tree (compressed trie)

Merge chains of single-child nodes into one edge holding a **sequence** of tokens. This is the standard choice (SGLang uses it).

```mermaid
graph TD
    R((root)) -->|"You are a"| N1(( ))
    N1 -->|"helpful assistant."| N2["{A, B}"]
    N1 -->|"pirate."| N3["{C}"]
    N2 -->|"User: hi"| N4["{A}"]
    N2 -->|"User: help me code"| N5["{B}"]
```

**Lookup** for a new prompt: walk down from the root matching tokens as far as possible. Each node passed records which replicas have that prefix. Result: for each replica, the length of its longest matched prefix.

**Insert** after routing: add the prompt's path and tag the nodes with the chosen replica.

**Eviction:** the tree grows forever unless pruned. Options: drop entries older than T seconds, or cap tokens tracked per replica to roughly match its real cache capacity (LRU).

Cost: lookup is O(prompt length), independent of how many prompts are stored.

### Prefix-block hashing

An alternative that avoids a tree. Split the prompt into fixed blocks of *B* tokens and **chain** the hashes:

```
blocks:  [b0][b1][b2][b3]
h0 = hash(b0)
h1 = hash(h0 + b1)
h2 = hash(h1 + b2)
h3 = hash(h2 + b3)
```

Because each hash includes its predecessor, **`h2` identifies the whole prefix b0–b2**, not just block b2. Matching becomes: find the largest *k* such that `h_k` is in the replica's set. This is the same trick vLLM uses internally.

Trade-off vs. radix tree: simpler and uses a hash map, but match granularity is limited to whole blocks.

### Consistent hashing

The problem: you want each prefix to have a **default home replica**, so new prompts with a common prefix converge on the same place even before the router has seen them. Plain `hash(x) mod N` reassigns almost everything when N changes (a replica added or removed).

**Consistent hashing** places replicas and keys on a ring. A key goes to the **next replica clockwise**.

```
              0
          ┌───●───┐
     h(k3)·       · Replica A
        /           \
   B ●               · h(k1)  → goes to next clockwise: C
        \           /
     h(k2)·       ● Replica C
          └───────┘
```

- Adding or removing a replica only moves the keys between it and its neighbor (~1/N of keys).
- **Virtual nodes:** place each replica at many points on the ring (e.g. 100) to spread keys evenly.
- **Bounded loads** (Mirrokni et al., Google, 2017): if a key's home replica is above (1 + ε) × average load, walk to the next replica on the ring. This gives cache affinity with a hard cap on imbalance, which is exactly this project's tension in one algorithm.

In this project: hash the **first k prefix blocks** (e.g. the system prompt portion) onto the ring to choose a home replica.

---

## 7. Router design: putting it together

```mermaid
flowchart LR
    C[Client / load generator] --> R
    subgraph R[Router]
        T[Tokenize prompt] --> L[Look up prefix index<br/>radix tree or hash ring]
        L --> S[Score each replica:<br/>match − λ·load]
        S --> P[Pick best,<br/>fallback if overloaded]
        P --> U[Update index<br/>+ load counters]
    end
    R --> A[llama-server A]
    R --> B[llama-server B]
    R --> D[llama-server C]
    A & B & D -->|stream tokens + cache stats| R
```

### Scoring

A simple, tunable form:

```
score(replica) = matched_prefix_tokens(replica) − λ × load(replica)
```

- **λ = 0:** pure cache affinity
- **λ → ∞:** pure least-loaded
- `load` can be in-flight requests, or better, **pending prefill tokens**, which better reflects actual work queued.

Plus a guard: if the best replica's load > (1 + ε) × average, fall back to least-loaded or power of two choices.

### Approximate state

The router's index is a **guess**. It records where it *sent* prompts, not what each replica *still holds*. It goes wrong when:

- the replica evicted the prefix (memory pressure, slot reuse)
- the replica restarted
- tokenization at the router differs from the server's

Mitigations: expiry, capacity caps per replica, and comparing the router's predicted match against the `cache_n` that the server reports (a useful diagnostic metric).

### Tokenize or not?

- **Tokenize at the router** (same tokenizer as the model): exact token prefixes, but adds latency and CPU.
- **Hash characters or bytes**: fast and model-agnostic, but slightly inaccurate at boundaries.

Start with characters or bytes for simplicity, then compare.

---

## 8. Queueing theory you actually need

### Poisson arrivals

Real users arrive independently. That's modeled as a **Poisson process**: the gaps between arrivals are **exponentially distributed** with mean 1/λ, where λ is the arrival rate (req/s).

```python
gap = random.expovariate(rate)   # seconds until next request
```

This produces realistic bursts, unlike sending a request every 1/λ seconds exactly.

### Utilization and the latency cliff

**Utilization ρ = arrival rate ÷ service rate.** For a single server with random arrivals and service times (M/M/1 queue):

```
average time in system = service_time / (1 − ρ)
```

| ρ | Latency multiplier |
|---|---|
| 50% | 2× |
| 80% | 5× |
| 90% | 10× |
| 95% | 20× |

```
latency
  │                          ╱
  │                        ╱
  │                      ╱
  │                  __╱
  │         ______--
  │____-----
  └──────────────────────────── load (ρ)
  0%                     100%
```

**Why this matters for you:** prefix caching cuts service time (less prefill), which lowers ρ at the same arrival rate. Near saturation, a small cut in service time gives a **huge** latency drop. Expect your router's advantage to be biggest at moderate-to-high load. That's why you sweep request rates and plot curves instead of quoting one number.

### Little's Law

```
L = λ × W
(avg requests in system) = (arrival rate) × (avg time in system)
```

Useful sanity check: if 8 req/s arrive and each takes 0.5 s, about 4 are in flight on average.

---

## 9. Benchmarking methodology

### Open-loop vs. closed-loop load

| | Closed-loop | Open-loop |
|---|---|---|
| How | N clients, each waits for a response before sending the next | Requests sent on a fixed schedule (e.g. Poisson), regardless of responses |
| Problem | When the server slows, clients send less, hiding the slowdown | none for this purpose |
| Use for | Max throughput tests | **Latency measurements, which is what this project needs** |

**Coordinated omission:** a closed-loop generator stops sending while the server is stuck, so the worst latencies never get recorded. Use open-loop, and measure latency from the **scheduled** send time.

Exception: within one chat session, turn *k+1* naturally waits for turn *k*'s response (a user reads the reply first). So: **sessions** start on an open-loop Poisson schedule, and turns within a session are sequential, with an optional "think time".

### Fair comparison checklist

- Same pre-generated trace file (fixed random seed) for every policy
- Restart replicas between runs (cold, equal caches)
- Discard a warm-up period
- 3–5 repetitions per setting; report mean and spread
- Sweep request rate; don't quote a single load point
- Record hardware, model, quantization, replica count, and llama.cpp version

---

## 10. Related systems

Worth skimming to see how others approached the same problem:

- **SGLang**: RadixAttention (prefix cache inside one server) and a cache-aware router across workers
- **vLLM**: Automatic Prefix Caching, PagedAttention (block-based KV memory)
- **Preble** (research paper): distributed prompt scheduling that balances prefix reuse against load
- **llm-d / Kubernetes Gateway API Inference Extension**: prefix-aware scheduling for inference on Kubernetes
- **Consistent Hashing with Bounded Loads**: Mirrokni, Thorup, Zadimoghaddam (2017)
- **Power of Two Choices**: Mitzenmacher (2001 survey)

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Replica** | One running copy of the inference server |
| **Prefill** | Processing the whole prompt to build its KV cache |
| **Decode** | Generating output tokens one at a time |
| **KV cache** | Stored attention keys and values for already-processed tokens |
| **Prefix caching** | Keeping KV cache across requests to reuse shared prompt prefixes |
| **Cache hit** (here) | Prompt tokens served from cache instead of recomputed |
| **Slot** (llama.cpp) | One parallel sequence context inside `llama-server` |
| **Block** (vLLM) | Fixed-size chunk of tokens' KV cache, the unit of caching |
| **Eviction** | Removing cached entries when memory is full, usually LRU |
| **LRU** | Least recently used. Evict whatever was touched longest ago. |
| **GQA** | Grouped-query attention. Fewer K/V heads than query heads, which shrinks the KV cache. |
| **Radix tree** | Trie with single-child chains compressed into multi-token edges |
| **Consistent hashing** | Hash ring mapping that moves few keys when nodes change |
| **Virtual nodes** | Multiple ring positions per replica for an even spread |
| **TTFT** | Time to first token |
| **TPOT / ITL** | Time per output token / inter-token latency |
| **Goodput** | Throughput of requests meeting a latency target |
| **p50 / p99** | Median / 99th percentile latency |
| **Utilization (ρ)** | Fraction of time a server is busy |
| **Poisson process** | Random independent arrivals with exponential gaps |
| **Open-loop load** | Requests sent on a schedule regardless of responses |
| **Coordinated omission** | Benchmark bias where a slow server reduces its own measured load |
| **λ (in the scoring formula)** | Weight on load vs. cache match. Not the same as λ the arrival rate. |
