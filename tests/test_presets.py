"""Phase 8F + 8G: quality presets + geographic-name rejection."""
from __future__ import annotations

import argparse

import pytest

from monkeys.lexicon import GEOGRAPHIC_NAMES, build_lexicon
from monkeys.presets import QUALITY_PRESETS, VALID_PRESETS, apply_preset


def _ns(**kw):
    return argparse.Namespace(**kw)


def test_apply_preset_unknown_raises():
    with pytest.raises(ValueError):
        apply_preset(_ns(), "garbage", set())


def test_apply_preset_none_is_a_no_op():
    n = _ns(save_threshold=70, readability_threshold=65)
    apply_preset(n, None, set())
    assert n.save_threshold == 70
    assert n.readability_threshold == 65


def test_apply_preset_writes_default_fields():
    n = _ns(save_threshold=70, readability_threshold=65, min_coherence=0)
    apply_preset(n, "balanced", explicit_fields=set())
    assert n.save_threshold == QUALITY_PRESETS["balanced"]["save_threshold"]
    assert n.min_coherence == QUALITY_PRESETS["balanced"]["min_coherence"]


def test_apply_preset_does_not_override_explicit():
    n = _ns(save_threshold=99, readability_threshold=65, min_coherence=0)
    apply_preset(n, "balanced", explicit_fields={"save_threshold"})
    assert n.save_threshold == 99  # explicit wins
    # Other fields still receive preset.
    assert n.min_coherence == QUALITY_PRESETS["balanced"]["min_coherence"]


def test_all_presets_are_valid():
    assert "fast" in VALID_PRESETS
    assert "prose" in VALID_PRESETS
    assert "strict" in VALID_PRESETS
    assert "literary" in VALID_PRESETS


# ---- Phase 8G: geographic-name rejection ---- #

@pytest.mark.parametrize("name", ["senegal", "france", "london",
                                    "boston", "africa"])
def test_default_balanced_excludes_geographic_names(name, monkeypatch,
                                                     tmp_path):
    monkeypatch.chdir(tmp_path)
    try:
        lex = build_lexicon("balanced", 1, 18, use_cache=False)
    except Exception:
        pytest.skip("wordfreq unavailable")
    assert name not in lex.words, (
        f"{name!r} should be filtered by default reject_proper_nouns"
    )


def test_allow_geographic_names_keeps_them(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    try:
        lex = build_lexicon("balanced", 1, 18, use_cache=False,
                            allow_geographic_names=True)
    except Exception:
        pytest.skip("wordfreq unavailable")
    # At least one common geographic name should reappear.
    assert any(name in lex.words for name in
                ("london", "france", "russia", "tokyo"))


def test_geographic_names_constant_exposed():
    assert "london" in GEOGRAPHIC_NAMES
    assert "senegal" in GEOGRAPHIC_NAMES
    assert "the" not in GEOGRAPHIC_NAMES
