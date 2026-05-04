"""Phase 8I: native discovered mode honesty.

Discovered mode must save zero sentences when zero valid words have
been actually discovered. Assisted may save (it pre-seeds the pool).
Curated saves entirely from the pre-seeded vocabulary.
"""
from __future__ import annotations

import pytest

from monkeys.pos import POSGuesser
from monkeys.scoring import SentenceCandidate, annotate_source_purity
from monkeys.word_pool import WordPool

monkeys_native = pytest.importorskip("monkeys_native")


def test_native_with_impossible_dict_returns_zero_valid():
    """Native scanner with a dictionary of impossible words returns
    zero valid hits, so discovered mode would never grow the pool."""
    # 26-letter alphabet -> a 50-byte word can't appear in any random
    # batch (the longest token between two spaces would be ~10 bytes).
    impossible = [b"x" * 50, b"y" * 50, b"z" * 50]

    table = bytearray(256)
    n_space = 46
    base = 8
    extra = 2
    idx = 0
    for _ in range(n_space):
        table[idx] = 0x20
        idx += 1
    for i in range(26):
        slots = base + (1 if i < extra else 0)
        for _ in range(slots):
            table[idx] = ord("a") + i
            idx += 1
    table = bytes(table)

    sc = monkeys_native.NativeScanner(
        seed=42,
        batch_size=200_000,
        threads=4,
        table=list(table),
        dict_words=impossible,
        min_len=1, max_len=18,
        boundary_carry=True,
        recent_cap=64,
        counts_limit=100,
    )
    res = sc.scan_shard(50)
    assert res["valid"] == 0
    assert dict(res["valid_counts"]) == {}
    # If we're going to save sentences, the discovered pool must grow
    # from this -- it doesn't, so an honest discovered run stays empty.


def test_pool_with_only_seeded_words_marks_candidate_zero_discovered():
    """Curated/assisted mode pre-seeds the pool; candidates built from
    those words have discovered_word_count = 0 and discovered_ratio
    = 0.0. Save gates can use this to demand purity."""
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_many(["the", "cat", "ran"], source="seeded")
    c = SentenceCandidate(
        words=["the", "cat", "ran"],
        pos=["ART", "NOUN", "VERB"],
        template_name="t",
    )
    annotate_source_purity(c, pool.discovered, "assisted")
    assert c.discovered_word_count == 0
    assert c.seeded_word_count == 3
    assert c.discovered_ratio == 0.0
    assert c.discovered_content_word_count == 0


def test_pool_seeded_then_discovered_marks_correctly():
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_many(["the", "cat", "ran"], source="seeded")
    pool.add_counts({"cat": 5, "ran": 3}, source="discovered")
    # 'the' is only seeded; 'cat'/'ran' are discovered (and seeded).
    assert pool.discovered.get("the", 0) == 0
    assert pool.discovered["cat"] == 5
    assert pool.discovered["ran"] == 3
    c = SentenceCandidate(
        words=["the", "cat", "ran"],
        pos=["ART", "NOUN", "VERB"],
        template_name="t",
    )
    annotate_source_purity(c, pool.discovered, "assisted")
    assert c.discovered_word_count == 2  # cat + ran
    assert c.seeded_word_count == 1      # the
    assert c.discovered_ratio == round(2 / 3, 3)
