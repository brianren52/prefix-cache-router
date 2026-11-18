"""Phase 0, part 2: checks across several llama-server replicas.

Check 1 - Cache isolation
    Each replica must have its own cache. For each pair (A, B):
      1. send prefix P to A           -> miss on A
      2. send the same P to B         -> should ALSO be a miss (B never saw P)
      3. send P to A again            -> should be a hit (A still has P)
    If step 2 were a hit, replicas would be sharing cache and routing wouldn't matter.

Check 2 - Shared-hardware contention
    All replicas run on one Mac and share its GPU. This measures how much one
    replica's prefill slows when others prefill at the same moment:
      - k = 1: replica 0 handles a miss alone
      - k = 2..N: replicas 0..k-1 each start a miss at the same instant
    Reports replica 0's latency at each k, relative to running alone.

Usage:
    backends/launch_replicas.sh start 3
    python3 backends/replica_check.py --replicas 3 --prefix-tokens 2000

Each request uses a never-before-seen prefix (unless reusing one is the point),
so the server's per-slot cache from earlier requests can't affect results.
"""

import argparse
import statistics
import threading

from cache_check import build_prefix, complete

Q1 = "User: How do I return a damaged item?\nAssistant:"
Q2 = "User: Can I change my shipping address?\nAssistant:"


class Prefixes:
    """Hands out prefixes that have never been used, so each one starts as a miss."""

    def __init__(self, base: str, tokens: int):
        self.base, self.tokens, self.next_id = base, tokens, 1000

    def new(self) -> str:
        self.next_id += 1
        return build_prefix(self.base, self.tokens, self.next_id)


def warm_up(urls: list[str], prefixes: Prefixes) -> None:
    """One untimed long miss + short hit per replica, to compile GPU kernels."""
    for url in urls:
        p = prefixes.new()
        complete(url, p + Q1)
        complete(url, p + Q2)


def check_isolation(urls: list[str], prefixes: Prefixes) -> bool:
    print("\n=== Check 1: cache isolation ===")
    print(f"{'A -> B':>13} | {'A miss ms':>9} {'cache_n':>7} | {'B same-P ms':>11} {'cache_n':>7} | "
          f"{'A again ms':>10} {'cache_n':>7} | result")
    print("-" * 92)
    all_ok = True
    for i in range(len(urls)):
        j = (i + 1) % len(urls)
        p = prefixes.new()
        # We expect b to be cache miss and a2 to be cache hit
        a1_s, a1 = complete(urls[i], p + Q1)
        b_s, b = complete(urls[j], p + Q2)
        a2_s, a2 = complete(urls[i], p + Q2)

        total = a1.get("prompt_n", 0) + a1.get("cache_n", 0)
        b_isolated = b.get("cache_n", 0) < 0.1 * total   # B reused (almost) nothing
        a_cached = a2.get("cache_n", 0) > 0.9 * total    # A still had P
        ok = b_isolated and a_cached
        all_ok &= ok
        print(f"{f'{i} -> {j}':>13} | {a1_s * 1000:>9.1f} {a1.get('cache_n', '?'):>7} | "
              f"{b_s * 1000:>11.1f} {b.get('cache_n', '?'):>7} | "
              f"{a2_s * 1000:>10.1f} {a2.get('cache_n', '?'):>7} | {'PASS' if ok else 'FAIL'}")
    print("Expected: B's cache_n near 0 (isolated), A-again's cache_n near the full prompt (cached).")
    return all_ok


def concurrent_misses(urls: list[str], prompts: list[str]) -> list[float]:
    """Send prompts[k] to urls[k] for all k at the same instant; return ms per request."""
    barrier = threading.Barrier(len(urls))
    results = [0.0] * len(urls)

    def worker(k: int) -> None:
        barrier.wait()
        results[k] = complete(urls[k], prompts[k])[0] * 1000

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(len(urls))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def check_contention(urls: list[str], prefixes: Prefixes, rounds: int) -> None:
    print("\n=== Check 2: shared-hardware contention ===")
    print(f"{'concurrent':>10} | {'replica 0 median ms':>19} | {'slowdown vs alone':>17} | "
          f"{'all replicas median ms':>22}")
    print("-" * 80)
    alone = None
    for k in range(1, len(urls) + 1):
        r0_times, all_times = [], []
        # Rounds is the number of trials for a particular number of replicas
        for _ in range(rounds):
            # Build prompts before the barrier so tokenize calls aren't timed or overlapping.
            prompts = [prefixes.new() + Q1 for _ in range(k)]
            times = concurrent_misses(urls[:k], prompts)
            r0_times.append(times[0])
            all_times.extend(times)
        r0 = statistics.median(r0_times)
        alone = alone or r0
        print(f"{k:>10} | {r0:>19.1f} | {r0 / alone:>16.2f}x | {statistics.median(all_times):>22.1f}")
    print("Slowdown near 1x = replicas barely interfere. Near k x = they fully share one GPU.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicas", type=int, default=3)
    ap.add_argument("--base-port", type=int, default=8081)
    ap.add_argument("--prefix-tokens", type=int, default=2000,
                    help="must fit in one slot's context (CTX / SLOTS)")
    ap.add_argument("--rounds", type=int, default=3, help="repetitions per concurrency level")
    args = ap.parse_args()

    urls = [f"http://127.0.0.1:{args.base_port + i}" for i in range(args.replicas)]
    prefixes = Prefixes(urls[0], args.prefix_tokens)  # same model everywhere, so any replica can tokenize

    print(f"Replicas: {', '.join(urls)}")
    print("Warming up each replica with one untimed long-prompt trial...")
    warm_up(urls, prefixes)

    ok = check_isolation(urls, prefixes)
    check_contention(urls, prefixes, args.rounds)
    print(f"\nIsolation: {'all PASS' if ok else 'some FAILED - see table above'}")


if __name__ == "__main__":
    main()
