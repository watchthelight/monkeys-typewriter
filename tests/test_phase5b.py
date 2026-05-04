"""Phase 5: agreement-aware grammar, semantic + imageability scorers,
chapter modes."""
from __future__ import annotations

import json
import random

from monkeys.output import ChapterAccumulator
from monkeys.pos import POSGuesser, verb_categories
from monkeys.scoring import (
    ImageabilityScorer,
    SemanticScorer,
    SentenceCandidate,
    compute_interest,
)
from monkeys.sentence_builder import SentenceBuilder
from monkeys.word_pool import WordPool


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


# ---- verb_categories ----

def test_verb_linking():
    assert "linking" in verb_categories("is")
    assert "linking" in verb_categories("seem")


def test_verb_transitive():
    assert "transitive" in verb_categories("see")
    assert "transitive" in verb_categories("make")


def test_verb_intransitive():
    assert "intransitive" in verb_categories("run")
    assert "intransitive" in verb_categories("sleep")


def test_unknown_verb_defaults_to_intransitive():
    assert verb_categories("xyzzy") == {"intransitive"}


# ---- ImageabilityScorer ----

def test_imageability_high_for_concrete_words():
    c = cand(["the", "big", "dog", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    assert ImageabilityScorer.score(c) >= 70


def test_imageability_low_for_abstract_words():
    c = cand(["the", "idea", "becomes", "hope"],
             ["ART", "NOUN", "VERB", "NOUN"])
    s = ImageabilityScorer.score(c)
    assert s < 40


def test_imageability_returns_50_for_no_content_words():
    c = cand(["the", "a"], ["ART", "ART"])
    assert ImageabilityScorer.score(c) == 50


# ---- SemanticScorer ----

def test_semantic_animate_subject_animate_verb_bonus():
    animate = cand(["the", "cat", "thinks"], ["ART", "NOUN", "VERB"])
    # "table" is in CONCRETE_NOUNS but not ANIMATE_NOUNS -> inanimate
    inanimate_known = cand(["the", "table", "thinks"], ["ART", "NOUN", "VERB"])
    assert SemanticScorer.score(animate) > SemanticScorer.score(inanimate_known)


def test_semantic_neutral_for_unknown_subject():
    c = cand(["the", "xyzzy", "ran"], ["ART", "NOUN", "VERB"])
    assert SemanticScorer.score(c) == 60


def test_semantic_pronoun_subject_animate():
    c = cand(["she", "thinks"], ["PRON", "VERB"])
    assert SemanticScorer.score(c) > 60


# ---- compute_interest ----

def test_interest_uses_six_inputs():
    # Same grammar/readability/coherence/novelty; semantic+imageability
    # should still affect the result.
    plain = compute_interest(80, 80, 80, 50, semantic=20, imageability=20)
    rich = compute_interest(80, 80, 80, 50, semantic=80, imageability=80)
    assert rich > plain


def test_interest_floored_when_grammar_low():
    high = compute_interest(90, 90, 80, 80, 80, 80)
    low = compute_interest(20, 90, 80, 80, 80, 80)
    assert low < high * 0.7


# ---- agreement-aware mini grammar ----

def _seed_pool() -> WordPool:
    pool = WordPool(max_size=10_000, pos_guesser=POSGuesser())
    pool.add_many([
        "the", "a", "an",
        "i", "you", "we", "he", "she", "it", "they",
        "dog", "cat", "man", "woman", "tree", "river",
        "run", "see", "hold", "give", "make",
        "is", "am", "are", "was", "were", "have", "has", "had",
        "do", "does", "did",
        "big", "small", "old", "new", "happy",
        "in", "on", "at", "with", "to", "from",
        "quickly", "slowly", "now",
    ] * 3)
    return pool


def test_word_pool_sample_pos_filtered():
    pool = _seed_pool()
    rng = random.Random(0)
    allowed = {"is", "am", "was"}
    seen = set()
    for _ in range(40):
        w = pool.sample_pos_filtered("AUX", allowed, rng)
        if w is not None:
            seen.add(w)
    assert seen <= allowed
    assert seen


def test_grammar_builder_uses_agreement():
    """Over many samples, "i" should be paired with am/was/etc, not "is"."""
    rng = random.Random(0)
    pool = _seed_pool()
    builder = SentenceBuilder(pool, POSGuesser(), rng)
    bad_pairs = 0
    total = 0
    for _ in range(400):
        c = builder._build_grammar()  # type: ignore[attr-defined]
        if c is None:
            continue
        # Find PRON-AUX bigram and check agreement.
        for i in range(len(c.words) - 1):
            if c.pos[i] == "PRON" and c.pos[i + 1] == "AUX":
                pron, aux = c.words[i], c.words[i + 1]
                total += 1
                if pron == "i" and aux in {"is", "are", "were"}:
                    bad_pairs += 1
                if pron in {"he", "she", "it"} and aux in {"am", "are", "were"}:
                    bad_pairs += 1
                if pron in {"we", "they"} and aux in {"am", "is", "was"}:
                    bad_pairs += 1
    if total > 0:
        # The agreement-aware filter should drive bad_pairs to zero.
        assert bad_pairs == 0, f"{bad_pairs}/{total} pron-aux mismatches"


# ---- chapter modes ----

def test_chapter_bucket_closes_at_target(tmp_path):
    chap = ChapterAccumulator(
        target_size=3, md_path=str(tmp_path / "c.md"),
        jsonl_path=str(tmp_path / "c.jsonl"),
        pos=POSGuesser(), append=False, mode="bucket",
    )
    closed = False
    for _ in range(3):
        closed = chap.add("The dog ran.", 80, 80,
                          "plausible_sentence", ["the", "dog", "ran"], 80)
    chap.close()
    assert closed is True
    assert chap.chapter_count == 1


def test_chapter_theme_filters_off_topic(tmp_path):
    chap = ChapterAccumulator(
        target_size=3, md_path=str(tmp_path / "c.md"),
        jsonl_path=str(tmp_path / "c.jsonl"),
        pos=POSGuesser(), append=False, mode="theme",
    )
    # First sentence sets theme to longest content word -> "castle"
    chap.add("The castle stands.", 80, 80, "p", ["the", "castle", "stands"], 70)
    # On-theme: contains "castle"
    chap.add("A bright castle.", 80, 80, "p", ["a", "bright", "castle"], 65)
    # Off-theme: should be rejected, NOT closing the chapter.
    out = chap.add("The dog ran.", 80, 80, "p", ["the", "dog", "ran"], 70)
    assert out is False
    assert chap.current_size() == 2  # theme rejected the third


def test_chapter_theme_writes_theme_in_record(tmp_path):
    md = tmp_path / "c.md"
    jl = tmp_path / "c.jsonl"
    chap = ChapterAccumulator(
        target_size=2, md_path=str(md), jsonl_path=str(jl),
        pos=POSGuesser(), append=False, mode="theme",
    )
    chap.add("The castle stands.", 80, 80, "p", ["castle", "stands"], 70)
    chap.add("Bright castle gleams.", 80, 80, "p", ["castle", "gleams"], 65)
    chap.close()
    rec = json.loads(jl.read_text(encoding="utf-8").strip())
    assert rec["theme"] == "castle"
    assert rec["mode"] == "theme"


def test_chapter_anthology_writes_top_at_close(tmp_path):
    md = tmp_path / "c.md"
    jl = tmp_path / "c.jsonl"
    chap = ChapterAccumulator(
        target_size=5, md_path=str(md), jsonl_path=str(jl),
        pos=POSGuesser(), append=False, mode="anthology",
    )
    # add() should never auto-close in anthology mode.
    for i in range(7):
        out = chap.add(f"Sentence {i}.", 80, 80, "p", ["sentence"], i * 10)
        assert out is False
    chap.close()
    body = md.read_text(encoding="utf-8")
    assert "Anthology" in body
    rec = json.loads(jl.read_text(encoding="utf-8").strip())
    assert rec["mode"] == "anthology"
    # Sorted by interest desc -> sentence with highest interest first.
    assert rec["sentences"][0] == "Sentence 6."
