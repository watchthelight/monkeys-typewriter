"""Phase 7B: native (Rust) engine smoke. Skipped when extension is
not built."""
from __future__ import annotations

import string

import pytest

monkeys_native = pytest.importorskip("monkeys_native")


def _build_table(alphabet: str = string.ascii_lowercase,
                 space_prob: float = 0.18) -> bytes:
    n = len(alphabet)
    sp = max(0.0, min(1.0, space_prob))
    n_space = int(round(256 * sp))
    n_non = 256 - n_space
    base = n_non // n
    extra = n_non - base * n
    table = bytearray(256)
    idx = 0
    for _ in range(n_space):
        table[idx] = 0x20
        idx += 1
    for i, ch in enumerate(alphabet):
        slots = base + (1 if i < extra else 0)
        b = ord(ch)
        for _ in range(slots):
            table[idx] = b
            idx += 1
    return bytes(table)


def _scan(seed=42, batch=10_000, n=10, threads=1, dict_words=None):
    if dict_words is None:
        dict_words = [w.encode() for w in
                      ("the", "and", "of", "to", "in", "is", "it",
                       "a", "for", "that")]
    return monkeys_native.scan_batches(
        seed=seed,
        batch_size=batch,
        batches_per_thread=n,
        threads=threads,
        table=list(_build_table()),
        dict_words=dict_words,
        min_len=1,
        max_len=18,
        boundary_carry=True,
        recent_cap=64,
    )


def test_native_returns_expected_keys():
    res = _scan()
    for key in ("chars", "batches", "tokens", "valid",
                "longest_len", "recent"):
        assert key in res


def test_native_chars_match_request():
    res = _scan(batch=5000, n=4, threads=1)
    assert res["chars"] == 5000 * 4 * 1


def test_native_threads_scale_chars():
    a = _scan(threads=1)
    b = _scan(threads=4)
    assert b["chars"] == a["chars"] * 4


def test_native_finds_dictionary_words():
    res = _scan(seed=1, batch=100_000, n=20, threads=2)
    # Over 4M chars with ~17% spaces, we expect a non-trivial number
    # of dictionary hits even from this tiny dict.
    assert res["valid"] > 0
    assert res["tokens"] > res["valid"]


def test_native_table_must_be_256_bytes():
    with pytest.raises(ValueError):
        monkeys_native.scan_batches(
            seed=1, batch_size=100, batches_per_thread=1, threads=1,
            table=[0] * 100,  # wrong size
            dict_words=[],
            min_len=1, max_len=18,
            boundary_carry=False, recent_cap=8,
        )


def test_native_recent_words_are_decodable_strings():
    res = _scan(seed=2, batch=200_000, n=10, threads=2)
    assert all(isinstance(w, str) for w in res["recent"])


def test_native_seed_reproducible():
    a = _scan(seed=12345, batch=10_000, n=5, threads=2)
    b = _scan(seed=12345, batch=10_000, n=5, threads=2)
    # Same seed -> identical totals.
    assert a["chars"] == b["chars"]
    assert a["valid"] == b["valid"]
