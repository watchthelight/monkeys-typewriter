"""Phase 8E + 8H: centralised pipeline + clause validator."""
from __future__ import annotations

from monkeys.clause import clause_violations
from monkeys.config import Config
from monkeys.pipeline import passes_save_gates, score_candidate
from monkeys.pos import POSGuesser
from monkeys.scoring import SentenceCandidate
from monkeys.word_pool import WordPool


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


def _pool_with(words, source="discovered"):
    p = WordPool(max_size=1000, pos_guesser=POSGuesser())
    p.add_many(words, source=source)
    return p


# ---- score_candidate ----

def test_score_candidate_fills_all_fields():
    pool = _pool_with(["the", "big", "cat", "ran", "to", "the", "river"])
    c = cand(["the", "big", "cat", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    cfg = Config()
    score_candidate(c, cfg, pool, syllables=None)
    assert c.score > 0
    assert c.read_score > 0
    assert c.coherence_score > 0
    assert c.semantic_score > 0
    assert c.imageability_score > 0
    assert c.interest_score > 0
    assert c.fog_score >= 0
    assert c.classification != ""
    assert c.rendered.endswith(".")
    # source purity reflects the discovered pool we built.
    assert c.discovered_word_count == 7
    assert c.seeded_word_count == 0


# ---- passes_save_gates ----

def test_gates_pass_default_for_clean_sentence():
    pool = _pool_with(["the", "big", "cat", "ran", "to", "the", "river"])
    c = cand(["the", "big", "cat", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    cfg = Config()
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert ok, reasons


def test_gates_fail_on_low_grammar():
    pool = _pool_with(["the", "cat"])
    c = cand(["of"], ["PREP"])
    cfg = Config(save_threshold=80)
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert not ok
    assert any(r.startswith("grammar<") for r in reasons)


def test_gates_collect_multiple_reasons():
    pool = _pool_with(["dog"])
    c = cand(["dog", "dog"], ["NOUN", "NOUN"])
    cfg = Config(save_threshold=70, readability_threshold=70,
                 min_coherence=70, min_interest=80)
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert not ok
    # Multiple gates should have fired.
    assert len(reasons) >= 2


def test_gates_min_discovered_content_words():
    # Pool seeded only -- discovered map empty.
    pool = WordPool(max_size=1000, pos_guesser=POSGuesser())
    pool.add_many(["the", "big", "cat", "ran"], source="seeded")
    c = cand(["the", "big", "cat", "ran"],
             ["ART", "ADJ", "NOUN", "VERB"])
    cfg = Config(save_threshold=0, readability_threshold=0,
                 min_discovered_content_words=1)
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert not ok
    assert any("discovered_content" in r for r in reasons)


def test_gates_reject_unknown_pos():
    pool = _pool_with(["the", "cat"])
    c = cand(["the", "qzxr", "ran"], ["ART", "UNK", "VERB"])
    cfg = Config(reject_unknown_pos=True, save_threshold=0,
                 readability_threshold=0)
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert not ok
    assert "unknown_pos" in reasons


# ---- clause violations ----

def test_clause_rejects_an_plural():
    c = cand(["an", "inches", "fell"], ["ART", "NOUN", "VERB"])
    issues = clause_violations(c)
    assert any(i.startswith("art_plural") for i in issues)


def test_clause_rejects_modal_past_participle():
    c = cand(["the", "swaps", "shall", "earmarked", "purposefully"],
             ["ART", "NOUN", "AUX", "VERB", "ADV"])
    issues = clause_violations(c)
    assert any(i.startswith("modal_pp") for i in issues)


def test_clause_rejects_modal_gerund():
    c = cand(["complaints", "may", "writing", "out"],
             ["NOUN", "AUX", "VERB", "PREP"])
    issues = clause_violations(c)
    assert any(i.startswith("modal_gerund") for i in issues)


def test_clause_rejects_bare_be_after_subject():
    c = cand(["other", "elemental", "root", "be", "playable"],
             ["ART", "ADJ", "NOUN", "AUX", "ADJ"])
    issues = clause_violations(c)
    assert any("bare_be_after" in i for i in issues)


def test_clause_rejects_possessive_subject():
    c = cand(["ours", "harrowing", "the", "rooms"],
             ["PRON", "VERB", "ART", "NOUN"])
    issues = clause_violations(c)
    assert any("poss_subject" in i for i in issues)


def test_clause_rejects_verb_cascade():
    c = cand(["certificates", "having", "trapping", "such", "complaints"],
             ["NOUN", "VERB", "VERB", "ART", "NOUN"])
    issues = clause_violations(c)
    # Only 2 VERBs; cascade requires 3+. Should NOT fire here.
    assert not any(i == "verb_cascade" for i in issues)
    c2 = cand(["a", "car", "running", "jumping", "falling"],
              ["ART", "NOUN", "VERB", "VERB", "VERB"])
    issues2 = clause_violations(c2)
    assert any(i == "verb_cascade" for i in issues2)


def test_clause_accepts_clean_sentences():
    c = cand(["the", "quiet", "river", "carried", "a", "silver", "branch"],
             ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"])
    assert clause_violations(c) == []
    c2 = cand(
        ["the", "patient", "engineer", "repaired", "the", "ancient", "machine"],
        ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"],
    )
    assert clause_violations(c2) == []


def test_gates_require_real_clause_rejects_modal_pp():
    pool = _pool_with(
        ["the", "swaps", "shall", "earmarked", "purposefully"])
    c = cand(["the", "swaps", "shall", "earmarked", "purposefully"],
             ["ART", "NOUN", "AUX", "VERB", "ADV"])
    cfg = Config(save_threshold=0, readability_threshold=0,
                 require_real_clause=True)
    score_candidate(c, cfg, pool, syllables=None)
    ok, reasons = passes_save_gates(c, cfg)
    assert not ok
    assert any(r.startswith("clause:") for r in reasons)
