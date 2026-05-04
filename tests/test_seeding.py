"""blake2b-based seed derivation: namespaced, reproducible, decorrelated."""
from __future__ import annotations

import random

from monkeys.seeding import derive


def test_same_inputs_same_seed():
    assert derive(42, "worker", 0) == derive(42, "worker", 0)


def test_different_namespaces_decorrelated():
    a = derive(42, "worker", 0)
    b = derive(42, "builder", 0)
    assert a != b


def test_different_indexes_decorrelated():
    seeds = {derive(42, "worker", i) for i in range(64)}
    # No collisions across 64 worker IDs.
    assert len(seeds) == 64


def test_seed_streams_reproducible():
    s = derive(7, "worker", 3)
    seq_a = [random.Random(s).random() for _ in range(5)]
    seq_b = [random.Random(s).random() for _ in range(5)]
    assert seq_a == seq_b


def test_negative_master_seed_works():
    a = derive(-1, "worker", 0)
    b = derive(-1, "worker", 0)
    assert a == b
    # Negative vs positive master are not the same seed.
    assert a != derive(1, "worker", 0)
