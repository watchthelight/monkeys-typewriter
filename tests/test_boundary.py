"""Token boundary handling: carry vs drop."""
from __future__ import annotations

from monkeys.workers import _scan_bytes, _scan_str


WORDS = {"hello", "world", "foo", "bar", "ab"}
WORD_BYTES = {w.encode("ascii") for w in WORDS}


# ---- str scanner ---- #

def test_str_drop_mode_accepts_partial_tokens():
    valid, _, tail, _ = _scan_str("hello world", "", WORDS, 1, 18, carry=False)
    assert valid == ["hello", "world"]
    assert tail == ""


def test_str_carry_holds_trailing_partial_token():
    # "hellow" is partial; it's not in the dictionary as a complete token.
    valid, _, tail, _ = _scan_str("hello worl", "", WORDS, 1, 18, carry=True)
    assert valid == ["hello"]
    assert tail == "worl"


def test_str_carry_completes_across_boundary():
    valid1, _, tail1, _ = _scan_str("hello wor", "", WORDS, 1, 18, carry=True)
    assert valid1 == ["hello"]
    assert tail1 == "wor"
    # Second batch ends in a space, so the trailing token resolves.
    valid2, _, tail2, _ = _scan_str("ld foo ", tail1, WORDS, 1, 18, carry=True)
    assert valid2 == ["world", "foo"]
    assert tail2 == ""


def test_str_carry_full_batch_is_one_partial():
    # Whole batch is letters, no spaces -- entire thing is a partial.
    _, _, tail, _ = _scan_str("foob", "", WORDS, 1, 18, carry=True)
    assert tail == "foob"


# ---- bytes scanner ---- #

def test_bytes_drop_mode():
    valid, _, tail, _ = _scan_bytes(b"hello world", b"", WORD_BYTES, 1, 18,
                                    carry=False)
    assert valid == ["hello", "world"]
    assert tail == b""


def test_bytes_carry_holds_partial_tail():
    valid, _, tail, _ = _scan_bytes(b"hello worl", b"", WORD_BYTES, 1, 18,
                                    carry=True)
    assert valid == ["hello"]
    assert tail == b"worl"


def test_bytes_carry_completes_across_boundary():
    v1, _, t1, _ = _scan_bytes(b"hello wor", b"", WORD_BYTES, 1, 18,
                               carry=True)
    assert v1 == ["hello"]
    v2, _, t2, _ = _scan_bytes(b"ld foo ", t1, WORD_BYTES, 1, 18, carry=True)
    assert v2 == ["world", "foo"]
    assert t2 == b""


def test_bytes_drop_vs_carry_same_complete_input():
    # When the input ends on a space, drop and carry should agree.
    drop_v, _, _, _ = _scan_bytes(b"hello world ", b"", WORD_BYTES, 1, 18,
                                  carry=False)
    carry_v, _, t, _ = _scan_bytes(b"hello world ", b"", WORD_BYTES, 1, 18,
                                   carry=True)
    assert drop_v == carry_v
    assert t == b""
