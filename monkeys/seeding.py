"""Deterministic, namespaced seed derivation.

XOR-based derivation has known collisions for adjacent worker IDs (a
two-bit flip pattern) and is not a hash. Using ``blake2b`` over the
master seed plus a namespace gives uniformly distributed worker seeds
that are still fully reproducible: same ``master`` + same ``namespace``
+ same ``idx`` always yields the same 64-bit seed.
"""

from __future__ import annotations

import hashlib


def derive(master: int, namespace: str, idx: int = 0) -> int:
    """Derive a 64-bit unsigned seed from (master, namespace, idx).

    ``master`` is signed-int-clamped to int64; ``namespace`` lets you
    keep different streams (e.g. ``"worker"`` vs ``"builder"``) totally
    independent without coordinating IDs across them.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(int(master).to_bytes(8, "little", signed=True))
    h.update(namespace.encode("utf-8"))
    h.update(int(idx).to_bytes(4, "little", signed=False))
    return int.from_bytes(h.digest()[:8], "little", signed=False)
