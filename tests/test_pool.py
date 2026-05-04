from __future__ import annotations

import random

from monkeys.pos import POSGuesser
from monkeys.word_pool import WordPool


def make_pool(max_size: int = 1000) -> WordPool:
    return WordPool(max_size, POSGuesser())


def test_add_many_increments_unique_only_for_new_words():
    pool = make_pool()
    pool.add_many(["dog", "cat"])
    assert pool.unique == 2
    pool.add_many(["dog", "dog", "man"])
    assert pool.unique == 3
    assert pool.counts["dog"] == 3


def test_sample_pos_returns_only_matching_tag():
    pool = make_pool()
    words = ["the", "a", "dog", "cat", "run", "jump", "big", "small"]
    pool.add_many(words * 2)
    rng = random.Random(0)
    arts = {pool.sample_pos("ART", rng) for _ in range(40)}
    nouns = {pool.sample_pos("NOUN", rng) for _ in range(40)}
    assert arts <= {"the", "a"}
    assert nouns <= {"dog", "cat"}


def test_sample_pos_returns_none_for_empty_bucket():
    pool = make_pool()
    pool.add_many(["dog"])
    assert pool.sample_pos("PREP", random.Random(0)) is None


def test_pos_cache_refreshes_after_additions():
    pool = make_pool()
    pool.add_many(["dog", "cat"])
    rng = random.Random(0)
    # Force cache build.
    [pool.sample_pos("NOUN", rng) for _ in range(5)]
    pool.add_many(["lion", "tiger"])
    seen = {pool.sample_pos("NOUN", rng) for _ in range(60)}
    assert "lion" in seen or "tiger" in seen


def test_eviction_keeps_unique_consistent():
    pool = WordPool(max_size=5, pos_guesser=POSGuesser())
    pool.add_many(["the", "a", "dog", "cat", "run", "jump", "big", "small"])
    # After eviction, unique must equal counts size.
    assert pool.unique == len(pool.counts)
    # Pool is at or below max_size.
    assert len(pool.counts) <= pool.max_size


def test_random_word_uses_cache():
    pool = make_pool()
    pool.add_many(["dog", "cat", "fish"])
    rng = random.Random(0)
    sampled = {pool.random_word(rng) for _ in range(40)}
    assert sampled <= {"dog", "cat", "fish"}


def test_longest_tracks_max_length():
    pool = make_pool()
    pool.add_many(["a", "abc", "abcdef", "abcd"])
    assert pool.longest == "abcdef"
