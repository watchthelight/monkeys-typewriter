from __future__ import annotations

import tempfile
from pathlib import Path

from monkeys.dictionary import DictionaryLoader, _build_fallback_words


def test_fallback_includes_essentials():
    words = _build_fallback_words()
    for w in ("a", "i", "an", "am", "the", "and", "is", "of"):
        assert w in words


def test_loader_returns_fallback_when_no_path_works():
    words, source = DictionaryLoader.load(None, 1, 18)
    assert source in ("embedded fallback", *DictionaryLoader.SYSTEM_PATHS)
    assert "a" in words
    assert "i" in words
    assert all(1 <= len(w) <= 18 for w in words)


def test_loader_filters_by_length():
    words, _ = DictionaryLoader.load(None, 4, 6)
    # Essentials still added (overrides length filter).
    assert "a" in words
    # All non-essential entries respect the length window.
    over = [w for w in words
            if w not in DictionaryLoader.ESSENTIAL_SHORT and len(w) > 6]
    assert over == []


def test_loader_uses_user_path():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "words.txt"
        p.write_text("apple\nbanana\nzebra\n", encoding="utf-8")
        words, source = DictionaryLoader.load(str(p), 1, 20)
        assert source == str(p)
        assert {"apple", "banana", "zebra"}.issubset(words)


def test_loader_skips_non_alpha_lines():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "words.txt"
        p.write_text("apple\nfoo123\nbanana\n42\n  \nzebra\n", encoding="utf-8")
        words, _ = DictionaryLoader.load(str(p), 1, 20)
        assert "apple" in words
        assert "banana" in words
        assert "zebra" in words
        assert "foo123" not in words
        assert "42" not in words
