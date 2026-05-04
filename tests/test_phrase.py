"""Phase 9C/9E: phrase validator + word features."""
from __future__ import annotations

from monkeys.features import infer_word_features
from monkeys.phrase_validator import phrase_violations
from monkeys.scoring import SentenceCandidate


def cand(words, pos):
    return SentenceCandidate(words=words, pos=pos, template_name="t")


# ---- features ---- #

def test_features_plural_noun():
    f = infer_word_features("senators", "NOUN")
    assert f.number == "pl"
    assert f.countability == "count"


def test_features_singular_noun():
    f = infer_word_features("bee", "NOUN")
    assert f.number == "sg"


def test_features_mass_noun():
    f = infer_word_features("water", "NOUN")
    assert f.countability == "mass"
    assert f.number == "sg"


def test_features_past_verb():
    f = infer_word_features("replaced", "VERB")
    assert f.verb_form == "past"


def test_features_gerund():
    f = infer_word_features("running", "VERB")
    assert f.verb_form == "gerund"


def test_features_modal_aux():
    f = infer_word_features("can", "AUX")
    assert f.verb_form == "modal"


def test_features_progressive_aux():
    f = infer_word_features("is", "AUX")
    assert f.verb_form == "linking"


def test_features_pronoun():
    f = infer_word_features("she", "PRON")
    assert f.number == "sg"
    assert f.person == 3
    assert f.animacy == "animate"


def test_features_article_a_singular_only():
    f = infer_word_features("a", "ART")
    assert f.number == "sg"
    f2 = infer_word_features("the", "ART")
    assert f2.number == "any"


# ---- phrase validator: reject Phase 8 known bad patterns ---- #

def test_rejects_companions_ran_per_a_senators():
    c = cand(
        ["companions", "ran", "per", "a", "senators"],
        ["NOUN", "VERB", "PREP", "ART", "NOUN"],
    )
    issues = phrase_violations(c, "balanced")
    # 'per' awkward + 'a senators' article-plural mismatch.
    assert any("awkward_prep" in i for i in issues)
    assert "article_plural_mismatch" in issues


def test_rejects_breakers_did_replaced_by_a_joy():
    c = cand(
        ["breakers", "did", "replaced", "by", "a", "joy"],
        ["NOUN", "AUX", "VERB", "PREP", "ART", "NOUN"],
    )
    issues = phrase_violations(c, "balanced")
    assert "bad_do_support" in issues


def test_rejects_an_inches_can_senegal():
    c = cand(
        ["an", "inches", "can", "senegal", "effects", "had"],
        ["ART", "NOUN", "AUX", "NOUN", "NOUN", "AUX"],
    )
    issues = phrase_violations(c, "balanced")
    assert "article_plural_mismatch" in issues
    # modal followed by NOUN with no verb between is broken.
    assert "modal_no_verb" in issues


def test_rejects_swaps_shall_earmarked():
    c = cand(
        ["the", "swaps", "shall", "earmarked", "purposefully"],
        ["ART", "NOUN", "AUX", "VERB", "ADV"],
    )
    issues = phrase_violations(c, "balanced")
    assert "modal_past_form" in issues


def test_rejects_modal_gerund_without_be():
    c = cand(
        ["complaints", "may", "writing", "out"],
        ["NOUN", "AUX", "VERB", "PREP"],
    )
    issues = phrase_violations(c, "balanced")
    assert "modal_gerund" in issues


def test_rejects_a_water_mass_noun():
    c = cand(["a", "water", "fell"], ["ART", "NOUN", "VERB"])
    issues = phrase_violations(c, "balanced")
    assert "article_mass_noun" in issues


def test_rejects_bare_copula_at_end():
    c = cand(["the", "old", "bee", "is"],
             ["ART", "ADJ", "NOUN", "AUX"])
    issues = phrase_violations(c, "balanced")
    assert "bare_copula" in issues


# ---- phrase validator: accept clean fixtures ---- #

def test_accepts_quiet_river_carried_branch():
    c = cand(
        ["the", "quiet", "river", "carried", "a", "silver", "branch"],
        ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"],
    )
    assert phrase_violations(c, "balanced") == []


def test_accepts_patient_engineer_repaired_machine():
    c = cand(
        ["the", "patient", "engineer", "repaired", "the", "ancient", "machine"],
        ["ART", "ADJ", "NOUN", "VERB", "ART", "ADJ", "NOUN"],
    )
    assert phrase_violations(c, "balanced") == []


def test_accepts_old_bee_is_alive_with_complement():
    c = cand(
        ["the", "old", "bee", "is", "alive"],
        ["ART", "ADJ", "NOUN", "AUX", "ADJ"],
    )
    assert phrase_violations(c, "balanced") == []


def test_accepts_companions_ran_through_market():
    c = cand(
        ["the", "companions", "ran", "through", "the", "market"],
        ["ART", "NOUN", "VERB", "PREP", "ART", "NOUN"],
    )
    assert phrase_violations(c, "balanced") == []


# ---- strictness levels ---- #

def test_strict_flags_unknown_pos():
    c = cand(["a", "thing", "qzxy"], ["ART", "NOUN", "UNK"])
    assert "unknown_pos" in phrase_violations(c, "strict")
    assert "unknown_pos" not in phrase_violations(c, "balanced")


def test_loose_skips_awkward_preposition():
    c = cand(["ran", "per", "the", "report"],
             ["VERB", "PREP", "ART", "NOUN"])
    bal = phrase_violations(c, "balanced")
    loose = phrase_violations(c, "loose")
    assert any("awkward_prep" in i for i in bal)
    assert all("awkward_prep" not in i for i in loose)


# ---- pipeline integration: Phase 9C says discovered+count_mode=none
# is rejected without unsafe flag ---- #

def test_config_rejects_discovered_without_counts():
    from monkeys.config import Config
    cfg = Config(lexicon_mode="discovered", native_count_mode="none")
    import pytest
    with pytest.raises(ValueError):
        cfg.validate()


def test_config_allows_discovered_no_counts_with_unsafe():
    from monkeys.config import Config
    cfg = Config(lexicon_mode="discovered", native_count_mode="none",
                 unsafe_no_discovered_counts=True)
    cfg.validate()  # no raise


def test_config_allows_curated_with_count_mode_none():
    from monkeys.config import Config
    cfg = Config(lexicon_mode="curated", native_count_mode="none")
    cfg.validate()  # no raise
