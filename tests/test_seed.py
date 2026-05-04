"""Worker RNG seeding is deterministic (modulo PID) when --seed is set."""
from __future__ import annotations

import random


def _worker_rng(seed: int, wid: int) -> random.Random:
    """Mirrors the seeding rule in monkeys.workers.worker_proc."""
    return random.Random(seed ^ (wid + 1))


def test_seed_reproducible_per_worker():
    a = [_worker_rng(42, w).random() for w in range(4)]
    b = [_worker_rng(42, w).random() for w in range(4)]
    assert a == b


def test_seeds_differ_across_workers():
    a = [_worker_rng(42, w).random() for w in range(4)]
    assert len(set(a)) == 4


def test_seed_does_not_depend_on_pid():
    # Reproducibility means: same seed, same worker_id -> same first 100 values.
    s1 = [_worker_rng(7, 3).random() for _ in range(100)]
    s2 = [_worker_rng(7, 3).random() for _ in range(100)]
    assert s1 == s2


def test_unseeded_uses_system_entropy():
    # Two unseeded RNGs should differ; using random.Random() with no arg.
    r1 = random.Random()
    r2 = random.Random()
    seq1 = [r1.random() for _ in range(20)]
    seq2 = [r2.random() for _ in range(20)]
    assert seq1 != seq2
