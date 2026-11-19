"""Radix tree tracking which replicas (probably) hold which prompt prefixes.

Works on characters rather than tokens: the router doesn't need the model's
tokenizer, and an exact character prefix implies (almost) the same token prefix.
Matched lengths are in characters; roughly 4 characters ≈ 1 token for English.

Each node stores, per replica, how many of that replica's *live* cached prompts
pass through it. A replica's cache is modeled as an LRU list of whole prompts with
a capacity (in characters and/or number of prompts). Evicting a prompt decrements
the counts along its path, so the tree only reflects what the router believes is
still cached.
"""

from collections import OrderedDict


def _common_len(edge: str, text: str, start: int) -> int:
    """Length of the common prefix of `edge` and `text[start:]`."""
    n = min(len(edge), len(text) - start)
    i = 0
    while i < n and edge[i] == text[start + i]:
        i += 1
    return i


class _Node:
    # edge is the text on the edge leading into this node, "" for root
    # children maps the first char of each child's edge to that child
    # refs stores for a replica, how many times its cached prompts has passed
    # through this node
    __slots__ = ("edge", "children", "refs")

    def __init__(self, edge: str = ""):
        self.edge = edge
        self.children: dict[str, _Node] = {}
        self.refs: dict[int, int] = {}  # replica -> live cached prompts through this node


class RadixIndex:
    def __init__(self, num_replicas: int, capacity_chars: int | None = None, max_prompts: int | None = None):
        self.root = _Node()
        self.capacity_chars = capacity_chars
        self.max_prompts = max_prompts
        # Lru is used as a ordered set of each replica (keys are the cached prompts)
        self.lru: list[OrderedDict[str, None]] = [OrderedDict() for _ in range(num_replicas)]
        self.used_chars = [0] * num_replicas

    # ---------- queries ----------

    def match(self, text: str) -> list[int]:
        """For each replica, the length (chars) of the longest cached prefix of `text`."""
        best = [0] * len(self.lru)
        node, i = self.root, 0
        while i < len(text):
            child = node.children.get(text[i])
            if child is None:
                break
            k = _common_len(child.edge, text, i)
            # Any replica holding the child's prefix holds every prefix of it too.
            for r in child.refs:
                best[r] = i + k
            if k < len(child.edge):
                break
            i += k
            node = child
        return best

    # ---------- updates ----------

    def insert(self, text: str, replica: int) -> None:
        """Record that `replica` now caches `text` (and so every prefix of it)."""
        if not text:
            return
        lru = self.lru[replica]
        if text in lru:
            lru.move_to_end(text)
            return
        self._add_path(text, replica, +1)
        lru[text] = None
        self.used_chars[replica] += len(text)
        self._evict(replica)

    def replace(self, old: str, new: str, replica: int) -> None:
        """`replica` extended its cached `old` into `new` (e.g. prompt -> prompt + reply)."""
        lru = self.lru[replica]
        if old in lru and old != new:
            del lru[old]
            self.used_chars[replica] -= len(old)
            self._add_path(old, replica, -1)
        self.insert(new, replica)

    def _over_capacity(self, replica: int) -> bool:
        lru = self.lru[replica]
        if self.max_prompts is not None and len(lru) > self.max_prompts:
            return True
        return self.capacity_chars is not None and self.used_chars[replica] > self.capacity_chars

    def _evict(self, replica: int) -> None:
        lru = self.lru[replica]
        while len(lru) > 1 and self._over_capacity(replica):
            old, _ = lru.popitem(last=False)
            self.used_chars[replica] -= len(old)
            self._add_path(old, replica, -1)

    def _add_path(self, text: str, replica: int, delta: int) -> None:
        """Adds the text to the radix index and update ref counts"""
        node, i = self.root, 0
        while i < len(text):
            c = text[i]
            child = node.children.get(c)
            if child is None:
                if delta < 0:
                    return  # nothing recorded (shouldn't happen)
                child = _Node(text[i:])
                node.children[c] = child
            else:
                k = _common_len(child.edge, text, i)
                if k < len(child.edge):
                    if delta < 0:
                        return  # path diverges (shouldn't happen)
                    child = self._split(node, child, k)

            if delta > 0:
                child.refs[replica] = child.refs.get(replica, 0) + 1
            else:
                left = child.refs.get(replica, 0) - 1
                if left > 0:
                    child.refs[replica] = left
                else:
                    child.refs.pop(replica, None)
                    if not child.refs:
                        # No replica holds this prefix, so none holds anything below it.
                        del node.children[c]
                        return
            i += len(child.edge)
            node = child

    @staticmethod
    def _split(parent: _Node, child: _Node, k: int) -> _Node:
        mid = _Node(child.edge[:k])
        mid.refs = dict(child.refs)
        child.edge = child.edge[k:]
        mid.children[child.edge[0]] = child
        parent.children[mid.edge[0]] = mid
        return mid
