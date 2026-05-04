"""Quality presets.

Each preset is a dict of ``{config_field: value}``. ``apply_preset``
fills the named fields onto the parsed args namespace ONLY for fields
the user did not explicitly set. Explicit CLI flags always win.

Precedence (highest -> lowest):
    1. Explicit CLI flag
    2. Preset value
    3. Config dataclass default
"""

from __future__ import annotations

QUALITY_PRESETS: dict[str, dict[str, object]] = {
    "fast": {
        # Mostly the current defaults. Listed explicitly so people can
        # diff against the others.
        "save_threshold": 70,
        "readability_threshold": 65,
    },
    "balanced": {
        "save_threshold": 76,
        "readability_threshold": 70,
        "min_coherence": 60,
        "min_collocation": 45,
        "require_phrase_validity": True,
        "phrase_strictness": "loose",
    },
    "prose": {
        "save_threshold": 84,
        "readability_threshold": 78,
        "min_coherence": 70,
        "min_semantic": 65,
        "min_interest": 70,
        "min_collocation": 60,
        "min_semantic_roles": 60,
        "min_fog": 7.0,
        "max_fog": 16.0,
        "min_avg_content_word_len": 5.0,
        "min_long_words": 1,
        "require_real_clause": True,
        "require_phrase_validity": True,
        "phrase_strictness": "balanced",
        "reject_unknown_pos": True,
        "metaphor_mode": "light",
        "semantic_generation": True,
    },
    "strict": {
        "save_threshold": 88,
        "readability_threshold": 82,
        "min_coherence": 75,
        "min_semantic": 70,
        "min_interest": 75,
        "min_collocation": 70,
        "min_semantic_roles": 70,
        "min_fog": 8.0,
        "max_fog": 15.0,
        "min_avg_content_word_len": 5.5,
        "min_long_words": 1,
        "min_complex_words": 1,
        "require_real_clause": True,
        "require_phrase_validity": True,
        "phrase_strictness": "strict",
        "reject_unknown_pos": True,
        "metaphor_mode": "off",
        "semantic_generation": True,
    },
    "literary": {
        "dictionary_profile": "literary",
        "lexicon_mode": "assisted",
        "long_word_bias": 0.25,
        "preferred_content_word_len": 6,
        "min_fog": 8.0,
        "max_fog": 18.0,
        "min_interest": 72,
        "min_collocation": 55,
        "min_semantic_roles": 55,
        "metaphor_mode": "light",
    },
}

VALID_PRESETS = tuple(QUALITY_PRESETS.keys())


def apply_preset(args, preset_name: str | None,
                 explicit_fields: set[str]) -> None:
    """Mutate ``args`` in place by writing preset values onto fields
    not present in ``explicit_fields``.

    ``args`` is the argparse Namespace; field names match the
    underscore-form attribute names (e.g. ``save_threshold``).
    """
    if not preset_name:
        return
    preset = QUALITY_PRESETS.get(preset_name)
    if preset is None:
        raise ValueError(
            f"unknown preset {preset_name!r}; choices={VALID_PRESETS}"
        )
    for field, value in preset.items():
        if field in explicit_fields:
            continue
        setattr(args, field, value)
