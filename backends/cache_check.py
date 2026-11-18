"""Phase 0 sanity check: does prefix caching actually speed up TTFT on one llama-server?

For each trial:
  1. MISS: send [unique long prefix][question A]  -> whole prompt must be prefilled
  2. HIT:  send [same prefix][question B]          -> prefix should come from KV cache

Each trial uses a prefix that starts differently, so the MISS request can never be
served from an earlier trial's cache.

Usage:
    llama-server -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8081 -c 4096 -np 1
    python3 backends/cache_check.py --prefix-tokens 2000 --trials 5

Standard library only; no installs needed.
"""

import argparse
import json
import statistics
import time
import urllib.request

TOPICS = [
    "billing", "shipping", "returns", "account security", "privacy",
    "warranty", "gift cards", "subscriptions", "refunds", "loyalty points",
]
ACTIONS = [
    "always confirm the customer's order number before discussing",
    "never promise a specific date when asked about",
    "escalate to a human agent for any dispute involving",
    "summarize the relevant policy in plain language for",
    "offer a link to the help center article on",
]


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def count_tokens(base: str, text: str) -> int:
    return len(post(f"{base}/tokenize", {"content": text})["tokens"])


def build_prefix(base: str, target_tokens: int, trial: int) -> str:
    """Deterministic, non-repetitive 'system prompt' of roughly target_tokens tokens.

    The trial number goes first so every trial's prefix differs at token 0.
    """
    header = (
        f"[Session {trial}] You are a customer support assistant for an online store. "
        "Follow these rules carefully:\n"
    )
    lines: list[str] = []
    i = 0
    while True:
        for _ in range(20):
            topic = TOPICS[i % len(TOPICS)]
            action = ACTIONS[(i // len(TOPICS)) % len(ACTIONS)]
            lines.append(f"Rule {i + 1}: You must {action} {topic} (case {i * 7 % 101}).")
            i += 1
        text = header + "\n".join(lines) + "\n\n"
        if count_tokens(base, text) >= target_tokens:
            return text


def complete(base: str, prompt: str) -> tuple[float, dict]:
    """Send one request; return (client-measured seconds, server timings).

    n_predict=1 means the request ends right after the first token, so client
    latency is a good stand-in for TTFT without needing streaming.
    """
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0,
        "cache_prompt": True,
    }
    start = time.perf_counter()
    resp = post(f"{base}/completion", payload)
    elapsed = time.perf_counter() - start
    timings = resp.get("timings", {})
    # Field names vary by llama.cpp version; keep whichever exist.
    if "tokens_cached" in resp:
        timings.setdefault("tokens_cached", resp["tokens_cached"])
    return elapsed, timings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8081")
    ap.add_argument("--prefix-tokens", type=int, default=2000)
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # Runs one untimed MISS + HIT pair first. The GPU compiles kernels on first use, and
    # long prefills use different kernels than short inputs, so a tiny "Hello" isn't
    # enough; the warm-up has to exercise both a long prefill and a short follow-up.
    # Trial id -1 gives it its own prefix, so it can't share cache with trial 0.
    print(f"Server: {base}")
    print("Warming up with one untimed long-prompt trial (first runs compile GPU kernels)...")
    warm_prefix = build_prefix(base, args.prefix_tokens, -1)
    complete(base, warm_prefix + "User: How do I return a damaged item?\nAssistant:")
    complete(base, warm_prefix + "User: Can I change my shipping address?\nAssistant:")

    # Loop over every trial to get the ms for cache miss, hit and other stats
    miss_ms, hit_ms, rows = [], [], []
    for t in range(args.trials):
        prefix = build_prefix(base, args.prefix_tokens, t)
        n_prefix = count_tokens(base, prefix)

        m_s, m_tim = complete(base, prefix + "User: How do I return a damaged item?\nAssistant:")
        h_s, h_tim = complete(base, prefix + "User: Can I change my shipping address?\nAssistant:")

        miss_ms.append(m_s * 1000)
        hit_ms.append(h_s * 1000)
        rows.append((t, n_prefix, m_s * 1000, m_tim, h_s * 1000, h_tim))

    # prompt_n is total number of tokens processed, cache_n is number of tokens in cache processed
    print(f"\n{'trial':>5} {'prefix_tok':>10} | {'MISS ms':>8} {'prompt_n':>8} {'cache_n':>7} | "
          f"{'HIT ms':>7} {'prompt_n':>8} {'cache_n':>7}")
    print("-" * 78)
    for t, n, m_ms, m_tim, h_ms, h_tim in rows:
        print(f"{t:>5} {n:>10} | {m_ms:>8.1f} {m_tim.get('prompt_n', '?'):>8} {m_tim.get('cache_n', '?'):>7} | "
              f"{h_ms:>7.1f} {h_tim.get('prompt_n', '?'):>8} {h_tim.get('cache_n', '?'):>7}")

    med_miss, med_hit = statistics.median(miss_ms), statistics.median(hit_ms)
    print("-" * 78)
    print(f"Median MISS: {med_miss:.1f} ms   Median HIT: {med_hit:.1f} ms   "
          f"Speedup: {med_miss / med_hit:.2f}x   TTFT reduction: {100 * (1 - med_hit / med_miss):.0f}%")

    # Fallback where older llama.cpp doesn't send cache_n
    if "cache_n" not in rows[0][5]:
        print("\nNote: server didn't report 'cache_n'. Raw timings from the last HIT request:")
        print(json.dumps(rows[-1][5], indent=2))


if __name__ == "__main__":
    main()
