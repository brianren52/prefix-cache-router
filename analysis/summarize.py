"""Summarize benchmark runs: one table row per (policy, rate), plus charts.

Reads every CSV (and its .json settings file) written by bench/loadgen.py in a
raw-results folder. Only requests with phase=measure count. If several runs share
a (policy, rate) - repeated runs - their metrics are averaged.

Metrics
  ttft p50/p90/p99   time to first token (ms)
  throughput         completed measured requests / measurement window (req/s)
  goodput            measured requests with TTFT under the SLO (default 500 ms)
                     / measurement window (req/s). Unlike throughput, this drops
                     when a policy overloads: requests still finish, but too slowly.
  hit rate           Σ cache_n / Σ (cache_n + prompt_n), token-weighted
  uncached tok/req   mean prompt_n (prefill work actually done per request)
  imbalance          busiest replica's prefill tokens / average − 1
  pred. overestimate share of requests where the router predicted >100 tokens
                     more cache than the replica actually reused (prefix policies)

Outputs (default: results/<raw folder name>/)
  summary.csv, summary.md, ttft.png, cache.png, throughput.png

Usage:
    .venv/bin/python analysis/summarize.py results/raw/smoke
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed colour + marker per policy (colour follows the policy, never its rank).
# Validated categorical slots 1-4 of the default palette; markers are the
# secondary encoding so identity never relies on colour alone.
STYLE = {
    "round_robin":  {"color": "#2a78d6", "marker": "o", "label": "Round-robin"},
    "least_loaded": {"color": "#eb6834", "marker": "s", "label": "Least-loaded"},
    "prefix_radix": {"color": "#1baf7a", "marker": "^", "label": "Prefix-aware (radix)"},
    "prefix_hash":  {"color": "#eda100", "marker": "D", "label": "Prefix-aware (hash)"},
}
ORDER = list(STYLE)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def pct(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile of an already-sorted list."""
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def summarize_run(csv_path: Path, slo_ms: float) -> dict | None:
    meta = json.loads(csv_path.with_suffix(".json").read_text())
    rows = list(csv.DictReader(csv_path.open()))
    measured = [r for r in rows if r["phase"] == "measure"]
    ok = [r for r in measured if r["ok"] == "True"]
    if not ok:
        return None

    ttft = sorted(float(r["ttft_ms"]) for r in ok)
    cache_n = [int(r["cache_n"] or 0) for r in ok]
    prompt_n = [int(r["prompt_n"] or 0) for r in ok]
    window = meta["duration"] - meta["warmup"]

    # Prefill work per replica (all replicas seen in this run, including idle ones).
    n_rep = max(int(r["replica"]) for r in rows if r["replica"] != "") + 1
    work = [0] * n_rep
    for r, p in zip(ok, prompt_n):
        work[int(r["replica"])] += p
    mean_work = statistics.fmean(work)

    # How often the router's prediction overstated what the replica really reused.
    chars_per_token = statistics.median(
        int(r["prompt_chars"]) / max(c + p, 1) for r, c, p in zip(ok, cache_n, prompt_n))
    predicted = [int(r["predicted_match_chars"] or 0) / chars_per_token for r in ok]
    over = None
    if any(predicted):
        over = sum(1 for pr, c in zip(predicted, cache_n) if pr - c > 100) / len(ok)

    return {
        "policy": meta["policy"],
        "req_rate": float(meta["req_rate"]),
        "run": str(csv_path),
        "requests": len(ok),
        "errors": len(measured) - len(ok),
        "ttft_p50": statistics.median(ttft),
        "ttft_p90": pct(ttft, 0.90),
        "ttft_p99": pct(ttft, 0.99),
        "throughput_rps": len(ok) / window,
        "goodput_rps": sum(1 for t in ttft if t < slo_ms) / window,
        "hit_rate": sum(cache_n) / max(sum(cache_n) + sum(prompt_n), 1),
        "uncached_tok_per_req": statistics.fmean(prompt_n),
        "imbalance": max(work) / mean_work - 1 if mean_work else 0.0,
        "pred_overestimate": over,
    }


def aggregate(runs: list[dict]) -> list[dict]:
    """Average repeated runs of the same (policy, rate)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["policy"], r["req_rate"])].append(r)
    out = []
    for (policy, rate), rs in groups.items():
        row = {"policy": policy, "req_rate": rate, "repeats": len(rs)}
        for k in rs[0]:
            if k in ("policy", "req_rate", "run"):
                continue
            vals = [r[k] for r in rs if r[k] is not None]
            row[k] = statistics.fmean(vals) if vals else None
        out.append(row)
    out.sort(key=lambda r: (r["req_rate"], ORDER.index(r["policy"]) if r["policy"] in ORDER else 99))

    # Change in p50 TTFT and goodput relative to round-robin at the same rate.
    rr = {r["req_rate"]: r for r in out if r["policy"] == "round_robin"}
    for r in out:
        b = rr.get(r["req_rate"])
        r["p50_vs_rr"] = (r["ttft_p50"] / b["ttft_p50"] - 1) if b else None
        r["goodput_vs_rr"] = (r["goodput_rps"] / b["goodput_rps"]) if b and b["goodput_rps"] else None
    return out


def fmt(v, kind: str) -> str:
    if v is None:
        return "–"
    return {"ms": f"{v:.0f}", "pct": f"{v:.1%}", "chg": f"{v:+.0%}", "f1": f"{v:.1f}",
            "f2": f"{v:.2f}", "int": f"{v:.0f}", "x": f"{v:.1f}×"}[kind]


COLUMNS = [  # (key, header, format)
    ("policy", "Policy", None), ("req_rate", "Rate (req/s)", "f1"), ("repeats", "Runs", "int"),
    ("requests", "Requests", "int"), ("errors", "Errors", "int"),
    ("ttft_p50", "p50 TTFT (ms)", "ms"), ("p50_vs_rr", "p50 vs RR", "chg"),
    ("ttft_p90", "p90 TTFT (ms)", "ms"), ("ttft_p99", "p99 TTFT (ms)", "ms"),
    ("throughput_rps", "Throughput (req/s)", "f2"), ("goodput_rps", "Goodput (req/s)", "f2"),
    ("goodput_vs_rr", "Goodput vs RR", "x"), ("hit_rate", "Hit rate", "pct"),
    ("uncached_tok_per_req", "Uncached tok/req", "int"), ("imbalance", "Imbalance", "pct"),
    ("pred_overestimate", "Pred. overestimate", "pct"),
]


def write_tables(rows: list[dict], out_dir: Path) -> str:
    with (out_dir / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([k for k, _, _ in COLUMNS])  # raw (unformatted) values below
        for r in rows:
            w.writerow([r.get(k) for k, _, _ in COLUMNS])
    lines = ["| " + " | ".join(h for _, h, _ in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    for r in rows:
        label = STYLE[r["policy"]]["label"] if r["policy"] in STYLE else str(r["policy"])
        cells: list[str] = [label] + [fmt(r.get(k), f or "f2") for k, _, f in COLUMNS[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md + "\n")
    return md


def _style_axes(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.set_xlabel("Request rate (req/s)", color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)


def _place_end_labels(ax, ends: list[tuple[float, float, str]]) -> None:
    """Label each line at its last point, nudging labels apart vertically so they
    never overlap (e.g. two policies ending at almost the same value)."""
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)  # minimum vertical spacing between label centres
    placed: list[tuple[float, float, str]] = []
    for x, y, text in sorted(ends, key=lambda e: e[1]):
        y_text = max(y, placed[-1][1] + gap) if placed else y
        placed.append((x, y_text, text))
    # If nudging pushed labels past the top, shift the whole stack down.
    overflow = placed[-1][1] - (hi - 0.02 * (hi - lo)) if placed else 0
    for x, y_text, text in placed:
        ax.annotate(text, (x, y_text - max(overflow, 0)), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_2)


def _plot_metric(ax, rows: list[dict], key: str, scale: float = 1.0) -> None:
    policies = [p for p in ORDER if any(r["policy"] == p for r in rows)]
    ends = []
    for p in policies:
        pts = sorted((r["req_rate"], r[key] * scale) for r in rows if r["policy"] == p and r[key] is not None)
        if not pts:
            continue
        xs, ys = zip(*pts)
        s = STYLE[p]
        ax.plot(xs, ys, color=s["color"], linewidth=2, marker=s["marker"], markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=s["label"], zorder=3)
        # Direct label at the line's end, in text ink (the marker beside it carries colour).
        ends.append((xs[-1], ys[-1], s["label"]))
    top = max((r[key] * scale for r in rows if r[key] is not None), default=1)
    ax.set_ylim(0, top * 1.15)  # headroom so top markers and labels aren't clipped
    _place_end_labels(ax, ends)
    rates = sorted({r["req_rate"] for r in rows})
    ax.set_xticks(rates)
    if len(rates) == 1:
        ax.set_xlim(rates[0] - 0.5, rates[0] + 1.0)  # room for the end labels
    else:
        span = rates[-1] - rates[0]
        ax.set_xlim(rates[0] - 0.1 * span, rates[-1] + 0.45 * span)


def plot(rows: list[dict], out_dir: Path, slo_ms: float) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": SURFACE})
    panels = [
        ("throughput.png", [("throughput_rps", "Throughput: completed requests", "req/s", 1.0),
                            ("goodput_rps", f"Goodput: requests with TTFT < {slo_ms:g} ms", "req/s", 1.0)]),
        ("ttft.png", [("ttft_p50", "Median time to first token", "ms", 1.0),
                      ("ttft_p99", "p99 time to first token", "ms", 1.0)]),
        ("cache.png", [("hit_rate", "KV-cache hit rate", "% of prompt tokens reused", 100.0),
                       ("uncached_tok_per_req", "Prefill work per request", "uncached tokens", 1.0)]),
    ]
    for filename, specs in panels:
        fig, axes = plt.subplots(1, len(specs), figsize=(11, 4.2))
        for ax, (key, title, ylabel, scale) in zip(axes, specs):
            _style_axes(ax, title, ylabel)
            _plot_metric(ax, rows, key, scale)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
                   fontsize=9, labelcolor=INK_2, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", help="folder of loadgen CSVs, e.g. results/raw/smoke")
    ap.add_argument("--out", help="output folder (default: results/<raw folder name>)")
    ap.add_argument("--slo-ms", type=float, default=500, help="TTFT target for goodput")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out_dir = Path(args.out) if args.out else Path("results") / raw.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip .partial.csv files left by an interrupted run_experiment.py.
    csvs = [p for p in sorted(raw.glob("**/*.csv")) if not p.name.endswith(".partial.csv")]
    runs = [s for p in csvs if (s := summarize_run(p, args.slo_ms))]
    if not runs:
        raise SystemExit(f"No measured requests found in {raw}")
    rows = aggregate(runs)
    print(write_tables(rows, out_dir))
    plot(rows, out_dir, args.slo_ms)
    print(f"\nWrote {out_dir}/summary.csv, summary.md, ttft.png, cache.png, throughput.png "
          f"({len(runs)} runs, goodput SLO {args.slo_ms:g} ms)")


if __name__ == "__main__":
    main()
