"""Routing proxy in front of several llama-server replicas.

Endpoints:
    POST /completion   forwarded to the replica the policy picks; streaming passes
                       through chunk by chunk. Adds response headers:
                         X-Replica          index of the replica that served it
                         X-Predicted-Match  chars the policy expected to be cached
    POST /tokenize     forwarded to replica 0 (same model everywhere)
    GET  /health       200 once the router is up
    GET  /stats        per-replica in-flight and routed counts (JSON)

Usage:
    backends/launch_replicas.sh start 4
    .venv/bin/python -m router.server --policy round_robin --num-replicas 4
    python3 backends/cache_check.py --url http://127.0.0.1:8000     # through the router
"""

import argparse
import json

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

from router.policies import POLICIES, ReplicaState


def _content_of(event_line: bytes) -> str:
    """Extract generated text from one SSE line ('data: {...}'), or '' if none."""
    if not event_line.startswith(b"data: "):
        return ""
    try:
        return json.loads(event_line[6:]).get("content", "")
    except ValueError:
        return ""


async def handle_completion(request: web.Request) -> web.StreamResponse:
    app = request.app
    body = await request.json()
    prompt = body.get("prompt")
    if not isinstance(prompt, str):
        return web.json_response({"error": "router only supports a string 'prompt'"}, status=400)

    replicas: list[ReplicaState] = app["replicas"]
    idx, predicted = app["policy"].choose(prompt, replicas)
    rep = replicas[idx]
    headers = {"X-Replica": str(idx), "X-Predicted-Match": str(predicted)}

    rep.inflight += 1
    rep.pending_chars += len(prompt)
    rep.routed += 1
    generated: list[str] = []
    ok = False
    try:
        async with app["http"].post(f"{rep.url}/completion", json=body) as upstream:
            if body.get("stream"):
                resp = web.StreamResponse(status=upstream.status, headers={
                    **headers, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
                await resp.prepare(request)
                buf = b""
                # Forward raw chunks immediately (don't wait for full lines), and
                # separately split them into lines to collect the generated text.
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        generated.append(_content_of(line.strip()))
                await resp.write_eof()
            else:
                data = await upstream.read()
                try:
                    generated.append(json.loads(data).get("content", ""))
                except ValueError:
                    pass
                resp = web.Response(status=upstream.status, body=data,
                                    headers={**headers, "Content-Type": "application/json"})
            ok = upstream.status == 200
    finally:
        rep.inflight -= 1
        rep.pending_chars -= len(prompt)

    if ok:
        # The replica now caches prompt + reply; let prefix-aware policies record that.
        app["policy"].on_complete(prompt, prompt + "".join(generated), idx)
    return resp


async def handle_tokenize(request: web.Request) -> web.Response:
    body = await request.read()
    url = request.app["replicas"][0].url
    async with request.app["http"].post(f"{url}/tokenize", data=body,
                                        headers={"Content-Type": "application/json"}) as upstream:
        return web.Response(status=upstream.status, body=await upstream.read(),
                            headers={"Content-Type": "application/json"})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "policy": request.app["policy"].name})


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response([
        {"replica": i, "url": r.url, "inflight": r.inflight, "routed": r.routed}
        for i, r in enumerate(request.app["replicas"])
    ])


async def _client_session(app: web.Application):
    # limit=0: no cap on concurrent upstream connections (the default of 100 would
    # silently queue requests inside the router and distort latency).
    app["http"] = ClientSession(connector=TCPConnector(limit=0),
                                timeout=ClientTimeout(total=None, sock_read=600))
    yield
    await app["http"].close()


def build_app(urls: list[str], policy_name: str, **policy_args) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["replicas"] = [ReplicaState(url=u.rstrip("/")) for u in urls]
    app["policy"] = POLICIES[policy_name](len(urls), **policy_args)
    app.cleanup_ctx.append(_client_session)
    app.router.add_post("/completion", handle_completion)
    app.router.add_post("/tokenize", handle_tokenize)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/stats", handle_stats)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=sorted(POLICIES), default="round_robin")
    ap.add_argument("--num-replicas", type=int, default=4)
    ap.add_argument("--base-port", type=int, default=8081, help="first replica port")
    ap.add_argument("--replicas", help="comma-separated replica URLs (overrides --num-replicas/--base-port)")
    ap.add_argument("--port", type=int, default=8000, help="router port")
    ap.add_argument("--seed", type=int, default=0)
    pr = ap.add_argument_group("prefix_radix options")
    pr.add_argument("--lam", type=float, default=0.25,
                    help="load penalty per in-flight request (~1 / slots per replica)")
    pr.add_argument("--min-match-chars", type=int, default=200, help="ignore shorter prefix matches")
    pr.add_argument("--load-eps", type=float, default=0.25, help="bounded-load slack: cap = (1+eps) x average")
    pr.add_argument("--min-load-cap", type=int, default=4,
                    help="load cap never goes below this (set to slots per replica)")
    pr.add_argument("--cache-ram-mib", type=float, default=256,
                    help="replicas' --cache-ram, used to estimate how much each replica can hold "
                         "(0 = assume unlimited)")
    args = ap.parse_args()

    urls = (args.replicas.split(",") if args.replicas
            else [f"http://127.0.0.1:{args.base_port + i}" for i in range(args.num_replicas)])

    # MiB of KV cache -> tokens (~12 KB/token for Qwen2.5-0.5B, see docs/concepts.md) -> chars (~4/token).
    capacity_chars = None
    if args.cache_ram_mib > 0:
        capacity_chars = int(args.cache_ram_mib * 1024 * 1024 / 12288 * 4)

    app = build_app(urls, args.policy, seed=args.seed, lam=args.lam, min_match_chars=args.min_match_chars,
                    load_eps=args.load_eps, min_load_cap=args.min_load_cap, capacity_chars=capacity_chars)
    print(f"Router on :{args.port}, policy={args.policy}, replicas={urls}")
    if args.policy == "prefix_radix":
        print(f"  lam={args.lam} min_match_chars={args.min_match_chars} load_eps={args.load_eps} "
              f"min_load_cap={args.min_load_cap} capacity_chars={capacity_chars or 'unlimited'}")
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
