"""Config.validate rejects every invalid field with a clear message."""
from __future__ import annotations

import pytest

from monkeys.config import Config


def _ok() -> Config:
    return Config()


def test_default_config_is_valid():
    _ok().validate()


@pytest.mark.parametrize("kw", [
    {"workers": -1},
    {"batch_size": 0},
    {"batch_size": -10},
    {"space_prob": -0.1},
    {"space_prob": 1.5},
    {"save_threshold": -1},
    {"save_threshold": 101},
    {"readability_threshold": 200},
    {"max_word_pool": 0},
    {"sentence_attempts_per_tick": -1},
    {"refresh_rate": 0},
    {"refresh_rate": -1.0},
    {"benchmark_seconds": 0},
    {"alphabet": ""},
    {"min_token_length": 0},
    {"max_token_length": 0, "min_token_length": 5},
    {"sentences_per_chapter": 0},
    {"engine": "garbage"},
    {"sentence_mode": "garbage"},
    {"boundary_mode": "garbage"},
    {"chapter_mode": "garbage"},
    {"output": ""},
    {"jsonl": ""},
])
def test_validate_rejects(kw):
    cfg = Config(**kw)
    with pytest.raises(ValueError):
        cfg.validate()


def test_effective_engine_falls_back_for_non_ascii():
    cfg = Config(engine="bytes", alphabet="αβγ")
    assert cfg.effective_engine == "choices"


def test_effective_engine_passes_through_for_ascii():
    cfg = Config(engine="bytes", alphabet="abcdefghij")
    assert cfg.effective_engine == "bytes"


def test_effective_engine_returns_choices_when_requested():
    cfg = Config(engine="choices", alphabet="abc")
    assert cfg.effective_engine == "choices"
