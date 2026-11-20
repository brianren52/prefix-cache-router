"""Routing policies.

Every policy implements:
    choose(prompt, replicas) -> (replica index, predicted cached chars)
    on_complete(prompt, full_text, replica)   # full_text = prompt + generated reply

`replicas` is the router's live list of ReplicaState. Policies read it but never
modify it; the server updates the counters.
"""

import math
import random
from dataclasses import dataclass

from router.radix import RadixIndex


@dataclass
class ReplicaState:
    url: str
    inflight: int = 0        # requests sent and not yet finished
    pending_chars: int = 0   # total prompt chars of in-flight requests (rough work estimate)
    routed: int = 0          # total requests routed here


def load_cap(replicas: list[ReplicaState], eps: float, floor: int = 1) -> int:
    """Max in-flight a replica may have *after* taking a new request.

    Bounded loads (Mirrokni et al. 2017): no replica may exceed (1 + eps) times
    the average load, counting the request being placed. `floor` keeps the cap
    from dropping below a replica's slot count: a replica with free slots runs a
    new request immediately, so excluding it only causes needless cache misses.
    """
    total = sum(r.inflight for r in replicas) + 1
    return max(floor, math.ceil((1 + eps) * total / len(replicas)))


class Policy:
    name = "base"

    def __init__(self, n: int, seed: int = 0, **_):
        self.n = n
        self.rng = random.Random(seed)  # seeded so tie-breaks are reproducible

    def choose(self, prompt: str, replicas: list[ReplicaState]) -> tuple[int, int]:
        raise NotImplementedError

    def on_complete(self, prompt: str, full_text: str, replica: int) -> None:
        pass

    def _least_loaded(self, replicas: list[ReplicaState]) -> int:
        # Fewest in-flight, then least pending work, then random (so ties don't all go to replica 0).
        return min(range(self.n), key=lambda i: (replicas[i].inflight, replicas[i].pending_chars, self.rng.random()))


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self, n: int, **kw):
        super().__init__(n, **kw)
        self.next = 0

    def choose(self, prompt, replicas):
        i = self.next
        self.next = (self.next + 1) % self.n
        return i, 0


class LeastLoaded(Policy):
    name = "least_loaded"

    def choose(self, prompt, replicas):
        return self._least_loaded(replicas), 0


class PrefixRadix(Policy):
    """Prefix-cache-aware routing with a radix tree and load-penalized scoring.

    For each replica under the load cap:
        score = matched_chars / prompt_chars − lam × inflight
    and the highest score wins (ties: less pending work, then random).

    - lam = 1 means one in-flight request costs about as much as a full cache hit
      saves. lam = 0 is pure cache affinity; large lam approaches least-loaded.
      With several slots per replica, in-flight requests run in parallel rather
      than queue, so lam ≈ 1 / slots is a better default (0.25 for 4 slots).
    - min_load_cap: the bounded-load cap never goes below this (set it to the
      slot count), so replicas with free slots are never excluded.
    - Matches shorter than min_match_chars count as 0, so a short shared start
      (e.g. a chat-template header) doesn't attract requests.
    - capacity_chars models each replica's cache size (LRU over whole prompts),
      so the tree forgets prefixes the replica has probably evicted.
    """

    name = "prefix_radix"

    def __init__(self, n, lam=0.25, min_match_chars=200, load_eps=0.25, min_load_cap=4,
                 capacity_chars=None, **kw):
        super().__init__(n, **kw)
        self.lam, self.min_match, self.eps, self.min_cap = lam, min_match_chars, load_eps, min_load_cap
        self.index = RadixIndex(n, capacity_chars=capacity_chars)

    def choose(self, prompt, replicas):
        matches = self.index.match(prompt)
        cap = load_cap(replicas, self.eps, self.min_cap)
        best, best_key = None, None
        for i, rep in enumerate(replicas):
            if rep.inflight + 1 > cap:
                continue
            m = matches[i] if matches[i] >= self.min_match else 0
            score = m / max(len(prompt), 1) - self.lam * rep.inflight
            key = (score, -rep.pending_chars, self.rng.random())
            if best_key is None or key > best_key:
                best, best_key = i, key
        if best is None:  # unreachable for eps >= 0, kept as a safety net
            best = self._least_loaded(replicas)
        # Record the prompt now, so a follow-up arriving before this request
        # finishes is still steered here.
        self.index.insert(prompt, best)
        return best, matches[best]

    def on_complete(self, prompt, full_text, replica):
        # The replica now holds prompt + reply, which the next turn will start with.
        self.index.replace(prompt, full_text, replica)


POLICIES = {p.name: p for p in (RoundRobin, LeastLoaded, PrefixRadix)}
