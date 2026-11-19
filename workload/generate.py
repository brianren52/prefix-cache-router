"""Generate a reproducible multi-turn chat workload trace.

The trace holds:
  - a few system prompts (shared across sessions, chosen by Zipf popularity)
  - sessions, each with a start time, a system prompt, and a list of turns
    (user message + think time before sending it)

Start times are a Poisson process at 1 session/s. The load generator rescales
them to the target rate, so every policy and every rate replays the *same*
sessions in the same order.

Only user messages are stored. The load generator appends each reply the model
actually generates, so turn k's prompt is exactly turn k-1's prompt + reply +
new user message (a strict prefix extension, which is what makes caching work).

Lengths are given in tokens and converted at ~4 characters per token.

Usage:
    python3 workload/generate.py                       # defaults -> workload/traces/chat.json
    python3 workload/generate.py --sessions 500 --seed 1 --out workload/traces/chat_s1.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path

CHARS_PER_TOKEN = 4

WORDS = (
    "order account payment refund shipping delivery address package invoice receipt "
    "subscription plan upgrade cancel renew discount coupon code price charge card "
    "bank transfer email password login security verify phone number support agent "
    "product item size color stock warehouse return exchange damaged missing late "
    "tracking carrier store online app website mobile notification message update "
    "please could would should help need want know check change confirm explain "
    "today tomorrow yesterday week month year morning evening quickly soon again "
    "the a an my your our this that these those with without from about for into "
    "and but or because if when while after before since until so then also just"
).split()

ROLES = [
    "a customer support assistant for an online electronics store",
    "a billing assistant for a mobile phone carrier",
    "a travel booking assistant for an airline",
    "a technical support assistant for a home internet provider",
    "an assistant for a food delivery service",
    "a help desk assistant for a university IT department",
    "an onboarding assistant for a banking app",
    "a returns and exchanges assistant for a clothing retailer",
]


def sentence(rng: random.Random, n_words: int) -> str:
    words = [rng.choice(WORDS) for _ in range(n_words)]
    return " ".join(words).capitalize() + "."


def text_of_tokens(rng: random.Random, tokens: int) -> str:
    """Random sentences totalling roughly `tokens` tokens."""
    target_chars = tokens * CHARS_PER_TOKEN
    out: list[str] = []
    length = 0
    while length < target_chars:
        s = sentence(rng, rng.randint(6, 16))
        out.append(s)
        length += len(s) + 1
    return " ".join(out)


def system_prompt(rng: random.Random, k: int, tokens: int) -> str:
    # The index goes first so different system prompts differ from character 0.
    header = f"System prompt {k}: You are {ROLES[k % len(ROLES)]}. Follow these rules.\n"
    rules: list[str] = []
    length = len(header)
    i = 1
    while length < tokens * CHARS_PER_TOKEN:
        rule = f"Rule {i}: {sentence(rng, rng.randint(8, 18))}"
        rules.append(rule)
        length += len(rule) + 1
        i += 1
    return header + "\n".join(rules)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Sessions represents "people" ie it's one user's conversation from start to finish
    ap.add_argument("--sessions", type=int, default=400)
    # System prompts are hidden instructions at the start of every chat
    ap.add_argument("--system-prompts", type=int, default=4)
    ap.add_argument("--system-tokens", type=int, default=300)
    ap.add_argument("--zipf", type=float, default=1.0, help="popularity skew of system prompts (0 = uniform)")
    ap.add_argument("--turns-min", type=int, default=4)
    ap.add_argument("--turns-max", type=int, default=8)
    ap.add_argument("--user-tokens-min", type=int, default=30)
    ap.add_argument("--user-tokens-max", type=int, default=100)
    ap.add_argument("--think-mean", type=float, default=3.0, help="mean seconds between a reply and the next turn")
    ap.add_argument("--reply-tokens", type=int, default=32,
                    help="only used for the size estimates printed here; the load generator sets n_predict")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="workload/traces/chat.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    systems = [system_prompt(rng, k, args.system_tokens) for k in range(args.system_prompts)]
    weights = [1 / (k + 1) ** args.zipf for k in range(args.system_prompts)]

    sessions = []
    t = 0.0
    for sid in range(args.sessions):
        t += rng.expovariate(1.0)  # Poisson arrivals, 1 session/s before rescaling
        n_turns = rng.randint(args.turns_min, args.turns_max)
        turns = [{
            "user": text_of_tokens(rng, rng.randint(args.user_tokens_min, args.user_tokens_max)),
            "think": 0.0 if k == 0 else rng.expovariate(1 / args.think_mean),
        } for k in range(n_turns)]
        sessions.append({
            "id": sid,
            "start": round(t, 4),
            "system": rng.choices(range(args.system_prompts), weights)[0],
            "turns": turns,
        })

    # Rough size estimates (tokens), assuming replies of --reply-tokens.
    prompt_tokens = []
    for s in sessions:
        length = len(systems[s["system"]]) / CHARS_PER_TOKEN
        for turn in s["turns"]:
            length += len(turn["user"]) / CHARS_PER_TOKEN + 3  # + "User:/Assistant:" framing
            prompt_tokens.append(length)
            length += args.reply_tokens
    mean_turns = statistics.fmean(len(s["turns"]) for s in sessions)

    trace = {
        "config": vars(args),
        "mean_turns": mean_turns,
        "system_prompts": systems,
        "sessions": sessions,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, indent=1))

    counts = [sum(s["system"] == k for s in sessions) for k in range(args.system_prompts)]
    print(f"Wrote {out}: {len(sessions)} sessions, {len(prompt_tokens)} requests, "
          f"{mean_turns:.2f} turns/session")
    print(f"System prompt popularity (sessions per prompt): {counts}")
    print(f"Prompt tokens (est.): mean {statistics.fmean(prompt_tokens):.0f}, "
          f"median {statistics.median(prompt_tokens):.0f}, max {max(prompt_tokens):.0f}")
    # Below is the percentage of prompt that is the system prompt (eventually is cached on all replicas)
    print(f"System prompt share of an average prompt: "
          f"{args.system_tokens / statistics.fmean(prompt_tokens):.0%}")
    print("Request rate ≈ session rate × turns/session, e.g.:")
    for rps in (1.0, 2.0, 2.5, 3.0):
        print(f"  {rps:.1f} req/s ≈ {rps / mean_turns:.3f} sessions/s")


if __name__ == "__main__":
    main()
