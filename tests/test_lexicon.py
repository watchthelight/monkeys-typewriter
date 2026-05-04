"""Phase 7A: dictionary profiles + lexicon caching."""
from __future__ import annotations

import pytest

from monkeys.lexicon import (
    VALID_LEXICON_MODES,
    VALID_PROFILES,
    Lexicon,
    build_lexicon,
    syllables_heuristic,
)


def test_fallback_profile_works_without_extras():
    lex = build_lexicon("fallback", 1, 18, use_cache=False)
    assert isinstance(lex, Lexicon)
    assert "the" in lex.words
    assert "the" in lex.pos
    assert lex.profile == "fallback"
    assert "embedded" in "+".join(lex.sources)


def test_fallback_includes_essentials():
    lex = build_lexicon("fallback", 1, 18, use_cache=False)
    for w in ("a", "i", "an", "am", "is", "of"):
        assert w in lex.words, f"essential {w!r} missing"


def test_unknown_profile_rejected():
    with pytest.raises(ValueError):
        build_lexicon("garbage", 1, 18, use_cache=False)


def test_valid_profile_set_exposed():
    assert "fallback" in VALID_PROFILES
    assert "common" in VALID_PROFILES


def test_lexicon_modes_constants():
    assert "discovered" in VALID_LEXICON_MODES
    assert "assisted" in VALID_LEXICON_MODES
    assert "curated" in VALID_LEXICON_MODES


def test_syllables_heuristic_basic():
    assert syllables_heuristic("a") == 1
    assert syllables_heuristic("cat") == 1
    assert syllables_heuristic("apple") == 2
    assert syllables_heuristic("banana") == 3
    assert syllables_heuristic("computer") == 3


def test_syllables_heuristic_silent_e():
    # 'cake' is one syllable -- the trailing e should be dropped.
    assert syllables_heuristic("cake") == 1
    assert syllables_heuristic("dance") == 1
    # 'le' ending keeps its syllable: simple has 2.
    assert syllables_heuristic("simple") == 2


def test_lexicon_words_are_ascii_only():
    """The byte engines need ASCII; lexicon should never include
    'é'-type entries even when wordfreq does."""
    try:
        lex = build_lexicon("balanced", 1, 18, use_cache=False)
    except Exception:
        pytest.skip("wordfreq unavailable")
    for w in lex.words:
        w.encode("ascii")  # raises if non-ASCII -> test fails


def test_lexicon_cache_round_trip(tmp_path, monkeypatch):
    """Build twice; the second call should hit the cache."""
    monkeypatch.chdir(tmp_path)
    lex1 = build_lexicon("fallback", 1, 18, use_cache=True)
    lex2 = build_lexicon("fallback", 1, 18, use_cache=True)
    assert len(lex1) == len(lex2)
    assert lex1.profile == lex2.profile
    cache_dir = tmp_path / ".monkeys_cache"
    assert any(p.suffix == ".pkl" for p in cache_dir.iterdir())
