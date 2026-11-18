"""Phase 0 sanity check: does prefix caching actually speed up TTFT on one llama-server?

Default mode - for each trial:
  1. MISS: send [unique long prefix][question A]  -> whole prompt must be prefilled
  2. HIT:  send [same prefix][question B]          -> prefix should come from KV cache

Each trial uses a prefix that starts differently, so the MISS request can never be
served from an earlier trial's cache.

--calibrate mode - measures the numbers the simulated replica needs:
  - prefill time vs. prompt length (is it linear? what's the fixed overhead?)
  - hit time vs. cached context length (does a long cached prefix still cost something?)
  - decode time per output token, at a short and a long context

Usage:
    llama-server -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8081 -c 4096 -np 1
    python3 backends/cache_check.py --prefix-tokens 2000 --trials 5
    python3 backends/cache_check.py --calibrate --out docs/calibration_gpu.json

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
Q1 = "User: How do I return a damaged item?\nAssistant:"
Q2 = "User: Can I change my shipping address?\nAssistant:"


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
    """Deterministic, non-repetitive 'system prompt' of at least target_tokens tokens.

    The trial number goes first so every trial's prefix differs at token 0.
    Lines are added 20 at a time, then trimmed back to the shortest version that
    still reaches the target, so the result lands close to target_tokens.
    """
    header = (
        f"[Session {trial}] You are a customer support assistant for an online store. "
        "Follow these rules carefully:\n"
    )

    def render(ls: list[str]) -> str:
        return header + "\n".join(ls) + "\n\n"

    lines: list[str] = []
    i = 0
    while True:
        for _ in range(20):
            topic = TOPICS[i % len(TOPICS)]
            action = ACTIONS[(i // len(TOPICS)) % len(ACTIONS)]
            lines.append(f"Rule {i + 1}: You must {action} {topic} (case {i * 7 % 101}).")
            i += 1
        if count_tokens(base, render(lines)) >= target_tokens:
            while len(lines) > 1 and count_tokens(base, render(lines[:-1])) >= target_tokens:
                lines.pop()
            return render(lines)


def complete(base: str, prompt: str, n_predict: int = 1, ignore_eos: bool = False) -> tuple[float, dict]:
    """Send one request; return (client-measured seconds, server timings).

    With n_predict=1 the request ends right after the first token, so client
    latency is a good stand-in for TTFT without needing streaming.
    ignore_eos=True forces exactly n_predict output tokens (for decode timing).
    """
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "cache_prompt": True,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    start = time.perf_counter()
    resp = post(f"{base}/completion", payload)
    elapsed = time.perf_counter() - start
    timings = resp.get("timings", {})
    # Field names vary by llama.cpp version; keep whichever exist.
    if "tokens_cached" in resp:
        timings.setdefault("tokens_cached", resp["tokens_cached"])
    return elapsed, timings


def warm_up(base: str, prefix_tokens: int) -> None:
    # Runs one untimed MISS + HIT pair first to warm up the GPU
    print("Warming up with one untimed long-prompt trial (first runs compile GPU kernels)...")
    warm_prefix = build_prefix(base, prefix_tokens, -1)
    complete(base, warm_prefix + Q1)
    complete(base, warm_prefix + Q2)


def run_cache_check(base: str, prefix_tokens: int, trials: int) -> None:
    # Loop over every trial to get the ms for cache miss, hit and other stats
    miss_ms, hit_ms, rows = [], [], []
    for t in range(trials):
        prefix = build_prefix(base, prefix_tokens, t)
        n_prefix = count_tokens(base, prefix)

        m_s, m_tim = complete(base, prefix + Q1)
        h_s, h_tim = complete(base, prefix + Q2)

        miss_ms.append(m_s * 1000)
        hit_ms.append(h_s * 1000)
        rows.append((t, n_prefix, m_s * 1000, m_tim, h_s * 1000, h_tim))

    # prompt_n is the number of tokens server computed during prefill
    # cache_n is number of tokens in cache processed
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


def fit_quadratic(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
    """Least-squares fit of y = a + b*x + c*x^2. Returns (a, b, c, r2).

    Prefill isn't linear in prompt length (attention compares each token with
    every earlier one), so a straight line gives a misleading, even negative,
    intercept. Needs at least 3 distinct x values.
    """
    def s(k: int) -> float:
        return sum(x ** k for x in xs)

    def t(k: int) -> float:
        return sum(y * x ** k for x, y in zip(xs, ys))

    # Normal equations, solved by Gaussian elimination (3x3, no numpy needed).
    m = [[s(0), s(1), s(2), t(0)],
         [s(1), s(2), s(3), t(1)],
         [s(2), s(3), s(4), t(2)]]
    for i in range(3):
        for j in range(i + 1, 3):
            f = m[j][i] / m[i][i]
            for k in range(i, 4):
                m[j][k] -= f * m[i][k]
    coef = [0.0, 0.0, 0.0]
    for i in reversed(range(3)):
        coef[i] = (m[i][3] - sum(m[i][k] * coef[k] for k in range(i + 1, 3))) / m[i][i]
    a, b, c = coef

    mean_y = statistics.fmean(ys)
    ss_res = sum((y - (a + b * x + c * x * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    return a, b, c, 1 - ss_res / ss_tot


def run_calibration(base: str, lengths: list[int], reps: int, decode_tokens: int) -> dict:
    trial_id = 2000  # separate id range from the cache check, so prefixes never collide

    # --- Prefill vs. prompt length, and hit cost vs. cached length ---
    print("\n=== Prefill and hit cost vs. prompt length ===")
    print(f"{'target':>6} | {'prompt_n':>8} {'miss ms':>8} {'server ms':>9} {'prefill tok/s':>13} | "
          f"{'cached':>6} {'hit ms':>7}")
    print("-" * 72)
    xs, ys = [], []  # (uncached tokens, client miss ms) for the prefill fit
    hx, hy = [], []  # (cached tokens, client hit ms) for the hit-cost fit
    by_len = {}
    for n in lengths:
        miss, server, tps, hit, cached = [], [], [], [], []
        for _ in range(reps):
            trial_id += 1
            prefix = build_prefix(base, n, trial_id)
            m_s, m_tim = complete(base, prefix + Q1)
            h_s, h_tim = complete(base, prefix + Q2)

            computed = m_tim.get("prompt_n", 0)
            xs.append(computed)
            ys.append(m_s * 1000)
            miss.append(m_s * 1000)
            server.append(m_tim.get("prompt_ms", float("nan")))
            tps.append(m_tim.get("prompt_per_second", float("nan")))
            hit.append(h_s * 1000)
            cached.append(h_tim.get("cache_n", 0))
            hx.append(h_tim.get("cache_n", 0))
            hy.append(h_s * 1000)
        row = {
            "prompt_tokens": int(statistics.median(xs[-reps:])),
            "miss_ms": statistics.median(miss),
            "server_prefill_ms": statistics.median(server),
            "prefill_tok_per_s": statistics.median(tps),
            "cached_tokens_on_hit": int(statistics.median(cached)),
            "hit_ms": statistics.median(hit),
        }
        by_len[n] = row
        print(f"{n:>6} | {row['prompt_tokens']:>8} {row['miss_ms']:>8.1f} {row['server_prefill_ms']:>9.1f} "
              f"{row['prefill_tok_per_s']:>13.0f} | {row['cached_tokens_on_hit']:>6} {row['hit_ms']:>7.1f}")

    pa, pb, pc, pr2 = fit_quadratic(xs, ys)
    h_slope, h_base = statistics.linear_regression(hx, hy)
    h_r2 = statistics.correlation(hx, hy) ** 2
    print("-" * 72)
    print(f"Miss fit: miss_ms ≈ {pa:.1f} + {pb:.4f}·n + {pc:.3e}·n²   (n = tokens computed, R² = {pr2:.4f})")
    print(f"Hit fit:  hit_ms  ≈ {h_base:.1f} + {h_slope:.5f}·cached_tokens   (R² = {h_r2:.4f})")
    if pr2 < 0.99:
        print("Note: miss fit R² < 0.99. Check the per-length tok/s column for outliers.")

    # --- Decode speed at a short and a long context ---
    print(f"\n=== Decode speed ({decode_tokens} output tokens, EOS ignored) ===")
    print(f"{'context':>7} | {'predicted_n':>11} {'decode ms':>9} {'ms/token':>8} {'tok/s':>6}")
    print("-" * 52)
    decode = {}
    for n in sorted({lengths[0], lengths[-1]}):
        per_tok, counts, durations = [], [], []
        for _ in range(reps):
            trial_id += 1
            _, tim = complete(base, build_prefix(base, n, trial_id) + Q1,
                              n_predict=decode_tokens, ignore_eos=True)
            pn, pms = tim.get("predicted_n", 0), tim.get("predicted_ms", float("nan"))
            counts.append(pn)
            durations.append(pms)
            per_tok.append(pms / pn if pn else float("nan"))
        ms_tok = statistics.median(per_tok)
        decode[n] = {"ms_per_token": ms_tok, "tok_per_s": 1000 / ms_tok}
        print(f"{n:>7} | {int(statistics.median(counts)):>11} {statistics.median(durations):>9.1f} "
              f"{ms_tok:>8.2f} {1000 / ms_tok:>6.0f}")

    # Decode cost per token as a line through the short- and long-context points.
    ctxs = sorted(decode)
    d_lo, d_hi = decode[ctxs[0]]["ms_per_token"], decode[ctxs[-1]]["ms_per_token"]
    d_slope = (d_hi - d_lo) / (ctxs[-1] - ctxs[0]) if len(ctxs) > 1 else 0.0
    d_base = d_lo - d_slope * ctxs[0]
    print(f"Decode fit: ms_per_token ≈ {d_base:.2f} + {d_slope:.6f}·context_tokens")

    # Latency model for the simulated replica (s = cached, u = uncached, e = s + u):
    #   ttft_ms   ≈ hit_base + hit_per_cached·s + prefill_linear·u + prefill_quad·(e² − s²)
    #   decode_ms ≈ output_tokens × (decode_base + decode_per_context·e)
    # With s = 0 this is the miss fit (hit_base stands in for its intercept);
    # with large s and small u it reproduces the hit fit.
    model = {
        "hit_base_ms": h_base,
        "hit_per_cached_ms": h_slope,
        "prefill_linear_ms": pb,
        "prefill_quad_ms": pc,
        "decode_base_ms": d_base,
        "decode_per_context_ms": d_slope,
    }
    print("\nSimulator model:")
    print(f"  ttft_ms   ≈ {h_base:.1f} + {h_slope:.5f}·s + {pb:.4f}·u + {pc:.3e}·(e² − s²)")
    print(f"  decode_ms ≈ output_tokens × ({d_base:.2f} + {d_slope:.6f}·e)")
    print("  (s = cached tokens, u = uncached tokens, e = s + u)")

    return {
        "server": base,
        "lengths": lengths,
        "reps": reps,
        "miss_fit": {"a_ms": pa, "b_ms_per_token": pb, "c_ms_per_token2": pc, "r2": pr2},
        "hit_fit": {"base_ms": h_base, "ms_per_cached_token": h_slope, "r2": h_r2},
        "model": model,
        "by_prompt_length": by_len,
        "decode_by_context": decode,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8081")
    ap.add_argument("--prefix-tokens", type=int, default=2000)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--calibrate", action="store_true", help="run calibration instead of the cache check")
    ap.add_argument("--lengths", default="250,500,1000,2000,3000",
                    help="calibration prompt lengths; longest + decode tokens must fit in one slot's context")
    ap.add_argument("--reps", type=int, default=3, help="calibration repetitions per length")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--out", help="save calibration results to this JSON file")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    print(f"Server: {base}")
    warm_up(base, args.prefix_tokens)

    if not args.calibrate:
        run_cache_check(base, args.prefix_tokens, args.trials)
        return

    lengths = sorted(int(x) for x in args.lengths.split(","))
    results = run_calibration(base, lengths, args.reps, args.decode_tokens)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved calibration to {args.out}")


if __name__ == "__main__":
    main()
