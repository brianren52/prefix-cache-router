"""Run a full benchmark: every policy at every request rate, from a clean state.

For each (repeat, rate, policy):
  1. restart all replicas (empty caches)
  2. warm each replica with an untimed long prompt (compiles GPU kernels)
  3. start the router with that policy (empty prefix index)
  4. run bench/loadgen.py against it
  5. stop the router
The policy order rotates at each rate, so slow drift (e.g. the machine heating up)
doesn't always penalize the same policy. Finished runs are skipped if the script
is restarted, so an interrupted experiment can be resumed with the same --name.
At the end it stops the replicas and runs analysis/summarize.py.

Usage:
    caffeinate -i .venv/bin/python -m bench.run_experiment --name main
    .venv/bin/python -m bench.run_experiment --name quick --rates 1.5 --duration 60 --warmup 15
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from backends.cache_check import warm_up

LAUNCH = "backends/launch_replicas.sh"


def sh(cmd: list[str], env: dict | None = None, check: bool = True) -> str:
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
    return out.stdout + out.stderr


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def restart_replicas(args) -> None:
    env = {**os.environ, "SLOTS": str(args.slots), "CTX": str(args.ctx),
           "EXTRA_ARGS": f"--cache-ram {args.cache_ram_mib:g}"}
    sh(["bash", LAUNCH, "stop"], env=env, check=False)
    time.sleep(1)
    sh(["bash", LAUNCH, "start", str(args.replicas)], env=env)
    status = sh(["bash", LAUNCH, "status"], env=env)
    if "NOT responding" in status:
        raise RuntimeError(f"Some replicas failed to start:\n{status}")
    for i in range(args.replicas):
        warm_up(f"http://127.0.0.1:{8081 + i}", 1000)


def start_router(args, policy: str) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "router.server", "--policy", policy,
           "--num-replicas", str(args.replicas), "--port", str(args.router_port),
           "--cache-ram-mib", f"{args.cache_ram_mib:g}", "--min-load-cap", str(args.slots),
           *args.router_args.split()]
    # Log to a file, not a pipe: an unread pipe fills up and would freeze the router.
    log_path = Path("logs") / f"router-{policy}.log"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{args.router_port}"
    for _ in range(50):
        if healthy(url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"Router exited:\n{log_path.read_text()[-2000:]}")
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("Router did not become healthy within 10s")


def stop_router(proc: subprocess.Popen | None) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=time.strftime("exp_%Y%m%d_%H%M"), help="results/raw/<name>/")
    ap.add_argument("--policies", default="round_robin,least_loaded,prefix_radix")
    ap.add_argument("--rates", default="1,2,2.5", help="request rates (req/s)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--trace", default="workload/traces/chat.json")
    ap.add_argument("--duration", type=float, default=180)
    ap.add_argument("--warmup", type=float, default=30)
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--cache-ram-mib", type=float, default=256)
    ap.add_argument("--router-port", type=int, default=8000)
    ap.add_argument("--router-args", default="", help='extra router flags, e.g. "--lam 0.5"')
    args = ap.parse_args()

    policies = args.policies.split(",")
    rates = [float(r) for r in args.rates.split(",")]
    out_dir = Path("results/raw") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if healthy(f"http://127.0.0.1:{args.router_port}"):
        raise SystemExit(f"Something is already serving on port {args.router_port}. Stop your router first.")

    # Record everything needed to reproduce this experiment.
    settings = {**vars(args), "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "llama_server": next((line for line in sh(["llama-server", "--version"], check=False).splitlines()
                                      if line.startswith("version")), "unknown"),
                "git_commit": sh(["git", "rev-parse", "--short", "HEAD"], check=False).strip(),
                "git_dirty": bool(sh(["git", "status", "--porcelain"], check=False).strip())}
    (out_dir / "experiment.json").write_text(json.dumps(settings, indent=2))

    plan = []
    for rep in range(args.repeats):
        for i, rate in enumerate(rates):
            k = (i + rep) % len(policies)
            for policy in policies[k:] + policies[:k]:  # rotate the order per rate
                plan.append((rep, rate, policy, out_dir / f"{policy}_r{rate:g}_rep{rep}.csv"))
    todo = [p for p in plan if not p[3].exists()]
    per_run = args.duration + 45  # restart + warm-up + tail, roughly
    print(f"Experiment '{args.name}': {len(plan)} runs ({len(plan) - len(todo)} already done). "
          f"Estimated time ≈ {len(todo) * per_run / 60:.0f} min")

    router = None
    try:
        for n, (rep, rate, policy, csv_path) in enumerate(todo, 1):
            print(f"\n[{n}/{len(todo)}] repeat={rep} rate={rate:g} policy={policy}")
            print("  restarting and warming up replicas...")
            restart_replicas(args)
            router = start_router(args, policy)
            tmp = csv_path.with_suffix(".partial.csv")
            subprocess.run([sys.executable, "-m", "bench.loadgen",
                            "--router", f"http://127.0.0.1:{args.router_port}", "--trace", args.trace,
                            "--req-rate", f"{rate:g}", "--duration", f"{args.duration:g}",
                            "--warmup", f"{args.warmup:g}", "--n-predict", str(args.n_predict),
                            "--policy", policy, "--out", str(tmp)], check=True)
            # Rename only after success, so a half-finished run is redone on resume.
            tmp.rename(csv_path)
            tmp.with_suffix(".json").rename(csv_path.with_suffix(".json"))
            stop_router(router)
            router = None
    finally:
        stop_router(router)
        print("\nStopping replicas...")
        sh(["bash", LAUNCH, "stop"], check=False)

    print("\nSummary:")
    subprocess.run([sys.executable, "analysis/summarize.py", str(out_dir)], check=False)


if __name__ == "__main__":
    main()
