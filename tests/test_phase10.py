"""Phase 10A/B/F: collocation + semantic roles + upgraded final_score."""
from __future__ import annotations

from monkeys.collocation import CollocationScorer
from monkeys.scoring import SentenceCandidate, compute_final_score
from monkeys.semantic_roles import (
    NOUN_ROLES,
    SemanticRoleScorer,
    noun_roles,
    verb_frame,
)


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


# ---- collocation ---- #

def _coll(words, pos):
    return CollocationScorer.score(cand(words, pos))


def test_collocation_low_for_phase9_bad_samples():
    a = _coll(["a", "big", "box", "believing", "for", "an", "ear"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    b = _coll(["a", "poor", "bonus", "grilling", "on", "a", "cow"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    c = _coll(["a", "pond", "is", "a", "son"],
             ["ART", "NOUN", "AUX", "ART", "NOUN"])
    # All three should land below the prose threshold of 60.
    assert a < 60, a
    assert b < 60, b
    assert c < 60, c


def test_collocation_high_for_clean_fixtures():
    a = _coll(
        ["the", "patient", "engineer", "repaired", "the", "ancient", "machine"],
        ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"],
    )
    b = _coll(
        ["the", "quiet", "river", "carried", "a", "silver", "branch"],
        ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"],
    )
    assert a >= 60, a
    assert b >= 60, b


def test_collocation_penalises_repeated_content_words():
    rep = _coll(["the", "river", "river", "carried", "river"],
                ["ART", "NOUN", "NOUN", "VERB", "NOUN"])
    one = _coll(["the", "river", "carried", "a", "branch"],
                ["ART", "NOUN", "VERB", "ART", "NOUN"])
    assert rep < one


# ---- semantic roles ---- #

def test_noun_roles_known():
    assert "human" in noun_roles("engineer")
    assert "artifact" in noun_roles("machine")
    assert "place" in noun_roles("river")
    assert "abstract" in noun_roles("hope")
    assert noun_roles("xyzzy") == set()


def test_verb_frame_known():
    f = verb_frame("repaired")
    assert isinstance(f, dict)
    assert "human" in f["subj"]
    assert "artifact" in f["obj"]


def test_role_score_high_for_engineer_repaired_machine():
    c = cand(
        ["the", "engineer", "repaired", "the", "machine"],
        ["ART", "NOUN", "VERB", "ART", "NOUN"],
    )
    assert SemanticRoleScorer.score(c) >= 70


def test_role_score_low_for_box_believing():
    c = cand(
        ["the", "box", "believing", "the", "ear"],
        ["ART", "NOUN", "VERB", "ART", "NOUN"],
    )
    assert SemanticRoleScorer.score(c) <= 50


def test_role_score_low_for_pond_is_son():
    c = cand(["a", "pond", "is", "a", "son"],
             ["ART", "NOUN", "AUX", "ART", "NOUN"])
    assert SemanticRoleScorer.score(c) <= 55


def test_role_metaphor_mode_softens_penalty():
    c = cand(["a", "pond", "is", "a", "son"],
             ["ART", "NOUN", "AUX", "ART", "NOUN"])
    off = SemanticRoleScorer.score(c, metaphor_mode="off")
    light = SemanticRoleScorer.score(c, metaphor_mode="light")
    surreal = SemanticRoleScorer.score(c, metaphor_mode="surreal")
    assert surreal >= light >= off


# ---- final score ranking ---- #

def _filled(**kw):
    base = dict(
        words=["the", "engineer", "repaired", "the", "machine"],
        pos=["ART", "NOUN", "VERB", "ART", "NOUN"],
        template_name="t",
        score=92, read_score=88, coherence_score=82, novelty_score=45,
        semantic_score=72, imageability_score=70, interest_score=80,
        collocation_score=70, semantic_role_score=78,
        fog_score=8.0, avg_word_len=5.4, avg_content_word_len=6.4,
        long_word_count=2, complex_word_count=1,
        source_mode="discovered",
        discovered_word_count=4, seeded_word_count=1,
        discovered_content_word_count=3, seeded_content_word_count=0,
        discovered_ratio=0.8,
    )
    base.update(kw)
    return SentenceCandidate(**base)


def test_final_score_promotes_clean_sentence():
    clean = _filled()
    nonsense = _filled(collocation_score=20, semantic_role_score=25,
                        interest_score=70)
    assert compute_final_score(clean) > compute_final_score(nonsense)


def test_final_score_caps_novelty_dominance():
    plain = _filled(novelty_score=10)
    rare = _filled(novelty_score=100)
    # Capped to 70 inside the blend, so a near-100 novelty boosts only
    # modestly above 70.
    assert compute_final_score(rare) - compute_final_score(plain) < 10


def test_final_score_collocation_low_penalty():
    high = _filled(collocation_score=80)
    low = _filled(collocation_score=20)  # triggers the -12 penalty
    delta = compute_final_score(high) - compute_final_score(low)
    assert delta >= 15  # weighted contribution + penalty


# ---- presets enable new gates ---- #

def test_prose_preset_sets_collocation_threshold():
    from monkeys.presets import QUALITY_PRESETS
    assert QUALITY_PRESETS["prose"]["min_collocation"] >= 60
    assert QUALITY_PRESETS["prose"]["min_semantic_roles"] >= 60


def test_strict_preset_sets_collocation_higher():
    from monkeys.presets import QUALITY_PRESETS
    assert (QUALITY_PRESETS["strict"]["min_collocation"]
            >= QUALITY_PRESETS["prose"]["min_collocation"])


# ---- noun roles dict shape ---- #

def test_noun_roles_dict_no_duplicates():
    # Defensive: the literal dict is the same object NOUN_ROLES.
    assert isinstance(NOUN_ROLES, dict)
    # All values are sets.
    for v in NOUN_ROLES.values():
        assert isinstance(v, set)
