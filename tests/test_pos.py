from __future__ import annotations

from monkeys.pos import PHRASE_NEXT, TEMPLATES, POSGuesser


def test_lookup_categories():
    p = POSGuesser()
    assert p.guess("the") == "ART"
    assert p.guess("an") == "ART"
    assert p.guess("i") == "PRON"
    assert p.guess("we") == "PRON"
    assert p.guess("my") == "PRON"
    assert p.guess("in") == "PREP"
    assert p.guess("and") == "CONJ"
    assert p.guess("is") == "AUX"
    assert p.guess("run") == "VERB"
    assert p.guess("dog") == "NOUN"
    assert p.guess("big") == "ADJ"
    assert p.guess("quickly") == "ADV"


def test_suffix_heuristics():
    p = POSGuesser()
    assert p.guess("happily") == "ADV"        # -ly
    assert p.guess("running") == "VERB"       # -ing
    assert p.guess("walked") == "VERB"        # -ed
    assert p.guess("fearful") == "ADJ"        # -ful
    assert p.guess("dangerous") == "ADJ"      # -ous
    assert p.guess("comical") == "ADJ"        # -al
    assert p.guess("widgets") == "NOUN"       # plural-ish
    assert p.guess("xyzzy") == "UNK"          # nothing matches


def test_caches_results():
    p = POSGuesser()
    p.guess("dog")
    assert "dog" in p.cache
    # Mutating cache directly proves the cache is hit.
    p.cache["dog"] = "ARBITRARY"
    assert p.guess("dog") == "ARBITRARY"


def test_phrase_next_built_from_pairs():
    assert "ART" in PHRASE_NEXT
    assert "NOUN" in PHRASE_NEXT["ART"]
    assert "ADJ" in PHRASE_NEXT["ART"]


def test_templates_well_formed():
    valid_tags = {"ART", "ADJ", "NOUN", "VERB", "AUX", "PRON",
                  "PREP", "CONJ", "ADV"}
    for tpl in TEMPLATES:
        assert len(tpl) >= 3
        for tag in tpl:
            assert tag in valid_tags
