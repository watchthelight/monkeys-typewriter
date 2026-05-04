"""Engine output sanity: distributions match the configured space_prob."""
from __future__ import annotations

import random
import string

from monkeys.config import Config
from monkeys.workers import (
    BytesEngine,
    BytesSplitEngine,
    ChoicesEngine,
    select_engine,
)


def _setup(engine_cls, space_prob=0.18, batch_size=200_000, seed=42):
    cfg = Config(batch_size=batch_size, space_prob=space_prob,
                 alphabet=string.ascii_lowercase)
    eng = engine_cls()
    eng.setup(cfg, random.Random(seed))
    return eng


def _space_ratio(buf):
    if isinstance(buf, bytes):
        return buf.count(b" ") / len(buf)
    return buf.count(" ") / len(buf)


def test_choices_engine_space_ratio_within_tolerance():
    e = _setup(ChoicesEngine)
    buf = e.generate()
    assert 0.16 < _space_ratio(buf) < 0.20


def test_bytes_engine_space_ratio_within_tolerance():
    # Bytes engine quantises to 1/256 buckets; ratio drift up to ~0.4 pp.
    e = _setup(BytesEngine)
    buf = e.generate()
    assert 0.16 < _space_ratio(buf) < 0.21


def test_bytes_split_engine_space_ratio_within_tolerance():
    e = _setup(BytesSplitEngine)
    buf = e.generate()
    assert 0.16 < _space_ratio(buf) < 0.21


def test_bytes_engine_letter_coverage_full_alphabet():
    # Every letter in the alphabet should appear over a 200k batch.
    e = _setup(BytesEngine, batch_size=200_000)
    buf = e.generate()
    seen = set(buf) - {0x20}
    expected = {ord(c) for c in string.ascii_lowercase}
    assert expected <= seen


def test_bytes_engine_letter_distribution_roughly_uniform():
    # Per-letter frequencies should cluster around (1 - space_prob) / 26.
    e = _setup(BytesEngine, batch_size=400_000, space_prob=0.18)
    buf = e.generate()
    # Expected per-letter ratio is (1 - 0.18) / 26 ~ 0.0315; allow a wide
    # band because the bytes engine quantises to 1/256 buckets.
    for letter in string.ascii_lowercase:
        ratio = buf.count(letter.encode("ascii")) / len(buf)
        assert 0.022 < ratio < 0.045, f"letter {letter!r} ratio={ratio}"


def test_select_engine_falls_back_for_non_ascii():
    cfg = Config(engine="bytes", alphabet="αβγδ")
    eng = select_engine(cfg)
    assert isinstance(eng, ChoicesEngine)


def test_select_engine_returns_bytes_for_ascii():
    cfg = Config(engine="bytes", alphabet=string.ascii_lowercase)
    eng = select_engine(cfg)
    assert isinstance(eng, BytesEngine)


def test_select_engine_returns_bytes_split():
    cfg = Config(engine="bytes-split", alphabet=string.ascii_lowercase)
    eng = select_engine(cfg)
    assert isinstance(eng, BytesSplitEngine)


def test_seeded_engines_reproducible():
    """Two engines with the same seed produce identical output."""
    a = _setup(BytesEngine, seed=1234)
    b = _setup(BytesEngine, seed=1234)
    out_a = a.generate()
    out_b = b.generate()
    assert out_a == out_b
