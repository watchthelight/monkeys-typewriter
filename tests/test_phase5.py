"""Phase 5: a/an agreement, mini grammar, novelty, coherence, interest."""
from __future__ import annotations

import random

from monkeys.pos import POSGuesser
from monkeys.scoring import (
    CoherenceScorer,
    GrammarScorer,
    NoveltyScorer,
    SentenceCandidate,
    compute_interest,
)
from monkeys.sentence_builder import SentenceBuilder
from monkeys.word_pool import WordPool


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


# ---- a / an agreement ----

def test_render_a_before_consonant():
    assert GrammarScorer.render(["a", "dog", "ran"]) == "A dog ran."


def test_render_a_corrected_to_an_before_vowel():
    assert GrammarScorer.render(["a", "owl", "flew"]) == "An owl flew."


def test_render_an_corrected_to_a_before_consonant():
    assert GrammarScorer.render(["an", "cat", "sat"]) == "A cat sat."


def test_render_an_kept_before_vowel():
    assert GrammarScorer.render(["an", "egg", "fell"]) == "An egg fell."


# ---- coherence ----

def test_coherence_high_for_clean_sentence():
    c = cand(["the", "big", "cat", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    assert CoherenceScorer.score(c) >= 80


def test_coherence_low_for_bad_bigrams():
    c = cand(["the", "the", "the", "the"], ["ART", "ART", "ART", "ART"])
    assert CoherenceScorer.score(c) < 30


# ---- novelty ----

def test_novelty_higher_for_rare_words():
    pool_counts = {"the": 1000, "cat": 500, "obscurity": 1}
    common = cand(["the", "cat"], ["ART", "NOUN"])
    rare = cand(["obscurity"], ["NOUN"])
    assert NoveltyScorer.score(rare, pool_counts) > NoveltyScorer.score(
        common, pool_counts
    )


def test_novelty_handles_missing_words():
    pool_counts = {"dog": 100}
    c = cand(["unknownword"], ["NOUN"])
    s = NoveltyScorer.score(c, pool_counts)
    assert s == 100  # missing word -> rarest possible


# ---- interestingness blend ----

def test_interest_floored_when_grammar_low():
    high = compute_interest(grammar=90, readability=90,
                            coherence=80, novelty=80)
    low_grammar = compute_interest(grammar=20, readability=90,
                                   coherence=80, novelty=80)
    assert low_grammar < high * 0.7


def test_interest_rewards_novelty():
    plain = compute_interest(grammar=80, readability=80,
                             coherence=80, novelty=10)
    novel = compute_interest(grammar=80, readability=80,
                             coherence=80, novelty=90)
    assert novel > plain


# ---- mini grammar builder ----

def _seed_pool() -> WordPool:
    pool = WordPool(max_size=10_000, pos_guesser=POSGuesser())
    seed_words = [
        "the", "a", "an", "this", "that",
        "i", "you", "we", "he", "she",
        "dog", "cat", "man", "woman", "tree", "house",
        "run", "see", "hold", "give", "make",
        "is", "was", "are", "have", "do",
        "big", "small", "old", "new", "happy",
        "in", "on", "at", "with", "to", "from",
        "quickly", "slowly", "now",
    ]
    pool.add_many(seed_words)
    return pool


def test_mini_grammar_builds_sentences():
    rng = random.Random(0)
    pool = _seed_pool()
    pos = POSGuesser()
    builder = SentenceBuilder(pool, pos, rng)
    hits = 0
    for _ in range(200):
        c = builder._build_grammar()  # type: ignore[attr-defined]
        if c is None:
            continue
        # Mini-grammar output should mostly clear the readability bar.
        from monkeys.scoring import ReadabilityScorer as R
        if R.score(c) >= 65:
            hits += 1
    assert hits >= 100


# ---- stream mode ----

def test_stream_returns_none_when_empty():
    rng = random.Random(0)
    pool = _seed_pool()
    builder = SentenceBuilder(pool, POSGuesser(), rng)
    assert builder.build_stream() is None


def test_stream_uses_appended_words():
    rng = random.Random(0)
    pool = _seed_pool()
    builder = SentenceBuilder(pool, POSGuesser(), rng)
    seq = ["the", "cat", "ran", "to", "the", "river"]
    builder.append_stream(seq)
    c = builder.build_stream()
    assert c is not None
    # Stream output is a contiguous slice of what was appended.
    text = " ".join(c.words)
    assert text in " ".join(seq)
