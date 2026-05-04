from __future__ import annotations

from monkeys.scoring import GrammarScorer, ReadabilityScorer, SentenceCandidate


def cand(words, pos, **kw):
    return SentenceCandidate(words=words, pos=pos, template_name="t", **kw)


# ---- GrammarScorer ----

def test_grammar_well_formed_sentence_scores_high():
    c = cand(["the", "big", "cat", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    s = GrammarScorer.score(c)
    assert s >= 90


def test_grammar_short_sentence_penalised():
    # 2-word "dog cat" picks up the all-NOUN-as-subject + ends-with-NOUN
    # bonuses but loses on length and verbless-ness; net score should sit
    # below the plausible-sentence threshold.
    c = cand(["dog", "cat"], ["NOUN", "NOUN"])
    s = GrammarScorer.score(c)
    assert s < 70


def test_grammar_classify_buckets():
    assert GrammarScorer.classify(20) == "nonsense"
    assert GrammarScorer.classify(40) == "word_salad"
    assert GrammarScorer.classify(60) == "weak_phrase"
    assert GrammarScorer.classify(75) == "plausible_sentence"
    assert GrammarScorer.classify(90) == "strong_sentence"


def test_grammar_render_capitalises_and_punctuates():
    assert GrammarScorer.render(["the", "dog", "ran"]) == "The dog ran."
    assert GrammarScorer.render([]) == ""
    assert GrammarScorer.render(["hi", "!"]) != "Hi!"  # render ends sentence with .


# ---- ReadabilityScorer ----

def test_readability_repeated_content_word_kills_score():
    c = cand(["sea", "fix", "in", "sea", "sat", "an", "hot", "sea"],
             ["NOUN", "VERB", "PREP", "NOUN", "VERB", "ART", "ADJ", "NOUN"])
    s = ReadabilityScorer.score(c)
    assert s < 70


def test_readability_pron_aux_disagreement():
    # "i are happy" -- 'i' demands 'am'/'was'/etc, not 'are'
    c = cand(["i", "are", "happy"], ["PRON", "AUX", "ADJ"])
    s = ReadabilityScorer.score(c)
    assert s < 60


def test_readability_object_pronoun_as_subject():
    c = cand(["me", "am", "sad"], ["PRON", "AUX", "ADJ"])
    s = ReadabilityScorer.score(c)
    assert s < 60


def test_readability_possessive_must_lead_noun_phrase():
    bad = cand(["my", "go", "any", "bag"], ["PRON", "VERB", "ART", "NOUN"])
    good = cand(["my", "big", "dog", "ran"],
                ["PRON", "ADJ", "NOUN", "VERB"])
    assert ReadabilityScorer.score(bad) < ReadabilityScorer.score(good)
    assert ReadabilityScorer.score(good) >= 70


def test_readability_too_short_or_too_long_floor():
    too_short = cand(["dog"], ["NOUN"])
    too_long = cand(["a"] * 20, ["ART"] * 20)
    assert ReadabilityScorer.score(too_short) <= 30
    assert ReadabilityScorer.score(too_long) <= 30


def test_readability_label_buckets():
    assert ReadabilityScorer.label(20) == "unreadable"
    assert ReadabilityScorer.label(40) == "rough"
    assert ReadabilityScorer.label(60) == "passable"
    assert ReadabilityScorer.label(75) == "readable"
    assert ReadabilityScorer.label(90) == "fluent"


def test_readability_clean_sentence_passes():
    c = cand(["the", "big", "cat", "ran", "to", "the", "river"],
             ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"])
    s = ReadabilityScorer.score(c)
    assert s >= 75
