"""Replay a chat workload trace against the router and record per-request metrics.

Load model
  - Session starts are open-loop: each session starts at its trace time, rescaled
    to the target request rate, whether or not the server is keeping up.
  - Turns within a session are sequential: turn k+1 is sent `think` seconds after
    turn k's reply finishes (a user reads the reply before answering).
  - Turn k's prompt = turn k-1's prompt + the reply the model actually generated +
    the new user message, so each prompt extends the previous one exactly.

Time windows (seconds from the start of the run)
  [0, warmup)          requests are labelled phase=warmup (excluded from results)
  [warmup, duration)   phase=measure
  >= duration          no new sessions start and no new turns are sent; in-flight
                       requests finish, then the run ends.

Output: one CSV row per request, plus a .json file with the run's settings.

Usage:
    .venv/bin/python -m bench.loadgen --trace workload/traces/chat.json --req-rate 2 \
        --out results/raw/test/round_robin_r2.csv
"""

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector

FIELDS = [
    "policy", "req_rate", "session", "turn", "system", "phase", "ok", "error",
    "replica", "predicted_match_chars", "prompt_chars",
    "send_s", "late_ms", "ttft_ms", "e2e_ms",
    "prompt_n", "cache_n", "predicted_n", "server_prompt_ms",
]


async def send(http: ClientSession, url: str, prompt: str, n_predict: int) -> dict:
    """One streaming request. Returns metrics plus the generated text."""
    payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
               "cache_prompt": True, "stream": True}
    row: dict = {"ok": False, "error": ""}
    content: list[str] = []
    t0 = time.perf_counter()
    try:
        async with http.post(f"{url}/completion", json=payload) as resp:
            row["replica"] = resp.headers.get("X-Replica", "")
            row["predicted_match_chars"] = resp.headers.get("X-Predicted-Match", "")
            if resp.status != 200:
                body = (await resp.text())[:150].replace("\n", " ")
                row["error"] = f"HTTP {resp.status}: {body}"
                row["content"] = ""
                return row
            buf = b""
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data: "):
                        continue
                    event = json.loads(line[6:])
                    text = event.get("content", "")
                    # TTFT = first event carrying text (or the final event, if the
                    # model stopped without generating anything).
                    if "ttft_ms" not in row and (text or event.get("stop")):
                        row["ttft_ms"] = (time.perf_counter() - t0) * 1000
                    content.append(text)
                    if event.get("stop"):
                        t = event.get("timings", {})
                        row.update(prompt_n=t.get("prompt_n"), cache_n=t.get("cache_n"),
                                   predicted_n=t.get("predicted_n"), server_prompt_ms=t.get("prompt_ms"))
            row["e2e_ms"] = (time.perf_counter() - t0) * 1000
            row["ok"] = "ttft_ms" in row
            if not row["ok"]:
                row["error"] = "no tokens received"
    except Exception as e:  # network errors, timeouts, bad JSON
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    row["content"] = "".join(content)
    return row


async def run_session(sess: dict, trace: dict, args, run_start: float, http: ClientSession,
                      rows: list[dict], stats: dict) -> None:
    scheduled = run_start + sess["start"] / args.session_rate
    await asyncio.sleep(max(0.0, scheduled - time.perf_counter()))
    prompt = trace["system_prompts"][sess["system"]]

    for k, turn in enumerate(sess["turns"]):
        if k > 0:
            await asyncio.sleep(turn["think"])
        send_at = time.perf_counter()
        if send_at - run_start >= args.duration:
            return  # run window closed: stop this session
        prompt += f"\n\nUser: {turn['user']}\nAssistant:"

        stats["inflight"] += 1
        stats["sent"] += 1
        row = await send(http, args.router, prompt, args.n_predict)
        stats["inflight"] -= 1
        stats["done"] += 1
        stats["errors"] += 0 if row["ok"] else 1

        send_s = send_at - run_start
        row.update(
            policy=args.policy, req_rate=args.req_rate, session=sess["id"], turn=k,
            system=sess["system"], phase="warmup" if send_s < args.warmup else "measure",
            prompt_chars=len(prompt), send_s=round(send_s, 3),
            # How late the load generator itself was for a session's first turn
            # (should stay near 0; if not, the client is the bottleneck).
            late_ms=round((send_at - scheduled) * 1000, 1) if k == 0 else "",
        )
        reply = row.pop("content", "")
        rows.append(row)
        if not row["ok"]:
            return  # can't build the next prompt without this reply
        prompt += reply


async def progress(stats: dict, run_start: float, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=15)
        except asyncio.TimeoutError:
            pass
        print(f"  t={time.perf_counter() - run_start:6.0f}s  sent={stats['sent']:5d}  "
              f"done={stats['done']:5d}  inflight={stats['inflight']:3d}  errors={stats['errors']}")


async def main_async(args) -> None:
    trace = json.loads(Path(args.trace).read_text())
    args.session_rate = args.req_rate / trace["mean_turns"]
    # Shift start times so the first session starts at t=0 instead of after an idle gap.
    offset = trace["sessions"][0]["start"]
    for s in trace["sessions"]:
        s["start"] -= offset
    # Only sessions that start inside the run window.
    sessions = [s for s in trace["sessions"] if s["start"] / args.session_rate < args.duration]

    async with ClientSession(connector=TCPConnector(limit=0),
                             timeout=ClientTimeout(total=None, sock_read=600)) as http:
        if not args.policy:
            async with http.get(f"{args.router}/health") as r:
                args.policy = (await r.json()).get("policy", "unknown")

        print(f"policy={args.policy} req_rate={args.req_rate} (≈{args.session_rate:.3f} sessions/s), "
              f"{len(sessions)} sessions, duration={args.duration}s, warmup={args.warmup}s")
        rows: list[dict] = []
        stats = {"sent": 0, "done": 0, "inflight": 0, "errors": 0}
        run_start = time.perf_counter()
        stop = asyncio.Event()
        reporter = asyncio.create_task(progress(stats, run_start, stop))
        await asyncio.gather(*(run_session(s, trace, args, run_start, http, rows, stats) for s in sessions))
        stop.set()
        await reporter
        wall = time.perf_counter() - run_start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: r["send_s"])
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    meta = {**vars(args), "trace_config": trace["config"], "wall_s": wall, "requests": len(rows),
            "errors": stats["errors"], "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    measured = [r for r in rows if r["phase"] == "measure" and r["ok"]]
    print(f"Done in {wall:.0f}s: {len(rows)} requests ({len(measured)} measured, {stats['errors']} errors) "
          f"-> {out}")
    if measured:
        ttfts = sorted(r["ttft_ms"] for r in measured)
        p = lambda q: ttfts[min(len(ttfts) - 1, int(q * len(ttfts)))]
        cached = sum(r["cache_n"] or 0 for r in measured)
        total = cached + sum(r["prompt_n"] or 0 for r in measured)
        print(f"  TTFT p50={p(0.5):.0f} ms  p99={p(0.99):.0f} ms  hit rate={cached / max(total, 1):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="http://127.0.0.1:8000")
    ap.add_argument("--trace", default="workload/traces/chat.json")
    ap.add_argument("--req-rate", type=float, required=True, help="target requests/s (converted to sessions/s)")
    ap.add_argument("--duration", type=float, default=180, help="seconds during which requests are sent")
    ap.add_argument("--warmup", type=float, default=30, help="first N seconds are labelled warmup")
    ap.add_argument("--n-predict", type=int, default=32, help="output tokens per request")
    ap.add_argument("--policy", default="", help="label for the CSV (default: ask the router)")
    ap.add_argument("--out", required=True, help="CSV path; settings go to the same name with .json")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
