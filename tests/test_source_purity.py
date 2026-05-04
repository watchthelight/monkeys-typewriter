"""Phase 8D: source-purity tracking on the WordPool + candidate."""
from __future__ import annotations

from monkeys.pos import POSGuesser
from monkeys.scoring import SentenceCandidate, annotate_source_purity
from monkeys.word_pool import WordPool


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


def test_pool_tracks_discovered_vs_seeded():
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_many(["the", "cat"], source="seeded")
    pool.add_many(["dog"], source="discovered")
    assert pool.seeded == {"the": 1, "cat": 1}
    assert pool.discovered == {"dog": 1}
    assert pool.counts == {"the": 1, "cat": 1, "dog": 1}


def test_pool_add_counts_increments_correctly():
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_counts({"dog": 5, "cat": 3}, source="discovered")
    assert pool.counts == {"dog": 5, "cat": 3}
    assert pool.discovered == {"dog": 5, "cat": 3}
    pool.add_counts({"dog": 2}, source="discovered")
    assert pool.counts["dog"] == 7
    assert pool.discovered["dog"] == 7


def test_pool_add_counts_zero_increment_skipped():
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_counts({"dog": 0, "cat": 5}, source="discovered")
    assert "dog" not in pool.counts
    assert pool.counts.get("cat") == 5


def test_pool_mixed_sources_keep_separate_buckets():
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_many(["the", "cat"], source="seeded")
    pool.add_many(["the", "dog"], source="discovered")
    assert pool.seeded["the"] == 1
    assert pool.discovered["the"] == 1
    assert pool.counts["the"] == 2


def test_annotate_source_purity_all_discovered():
    discovered = {"the": 5, "cat": 5, "ran": 5}
    c = cand(["the", "cat", "ran"], ["ART", "NOUN", "VERB"])
    annotate_source_purity(c, discovered, "discovered")
    assert c.discovered_word_count == 3
    assert c.seeded_word_count == 0
    assert c.discovered_ratio == 1.0
    assert c.discovered_content_word_count == 2  # NOUN + VERB
    assert c.source_mode == "discovered"


def test_annotate_source_purity_mixed():
    # Only 'cat' was actually produced from random text.
    discovered = {"cat": 3}
    c = cand(["the", "cat", "ran"], ["ART", "NOUN", "VERB"])
    annotate_source_purity(c, discovered, "assisted")
    assert c.discovered_word_count == 1
    assert c.seeded_word_count == 2
    assert c.discovered_ratio == round(1 / 3, 3)
    assert c.discovered_content_word_count == 1


def test_annotate_source_purity_handles_empty_words():
    c = cand([], [])
    annotate_source_purity(c, {}, "curated")
    assert c.source_mode == "curated"
    assert c.discovered_word_count == 0
    assert c.discovered_ratio == 0.0
