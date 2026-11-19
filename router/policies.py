"""Routing policies.

Every policy implements:
    choose(prompt, replicas) -> (replica index, predicted cached chars)
    on_complete(prompt, full_text, replica)   # full_text = prompt + generated reply

`replicas` is the router's live list of ReplicaState. Policies read it but never
modify it; the server updates the counters.
"""

import random
from dataclasses import dataclass


@dataclass
class ReplicaState:
    url: str
    inflight: int = 0        # requests sent and not yet finished
    pending_chars: int = 0   # total prompt chars of in-flight requests (rough work estimate)
    routed: int = 0          # total requests routed here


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


POLICIES = {p.name: p for p in (RoundRobin, LeastLoaded)}
