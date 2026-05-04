"""Worker process and pluggable char-generation engines.

Engines
-------
``ChoicesEngine`` calls ``random.Random.choices`` with cum_weights.
All C internals, but each call materialises a Python list of
``batch_size`` single-char strings before ``''.join``.

``BytesEngine`` builds a 256-byte translate table once, then per batch
calls ``rng.randbytes(N)`` and ``bytes.translate`` to produce a bytes
buffer of [a-z]+space directly. The worker scans those bytes with a
hand-rolled token finder (``bytes.find``) and decodes only the valid
tokens before sending them to the main process.

``BytesEngine`` (split variant, ``--engine bytes-split``) does the
translate step but then decodes the whole buffer to a str and uses
``str.split``. Kept for benchmarking; the direct-scan path is faster.

Boundary handling
-----------------
With ``--boundary-mode carry`` (default), each worker keeps a tail
buffer across batches so a token that straddles a batch boundary is
either resolved on the next batch or carried indefinitely. With
``--boundary-mode drop``, the partial last token is discarded -- a
small but cheap source of false-negatives.

Queue accounting
----------------
Generated counters (chars/tokens/batches) NEVER drop under backpressure;
they accumulate locally and are reported on the next successful put.
Only valid-word *string payloads* may be dropped, and only when the
local buffer grows beyond ``MAX_VALID_PER_MSG``. A separate
``valid_lost`` counter tracks that loss; ``queue_misses`` counts the
number of failed put attempts.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp  # noqa: F401  -- "mp.Queue" used as a type hint
import queue as queue_mod
import random
import signal
import time

from .config import Config
from .seeding import derive

MAX_VALID_PER_MSG = 4000


class _GenEngine:
    name: str = "base"
    # If True, generate() returns bytes; otherwise str.
    binary: bool = False

    def setup(self, cfg: Config, rng: random.Random) -> None:
        raise NotImplementedError

    def generate(self):  # -> str | bytes
        raise NotImplementedError


class ChoicesEngine(_GenEngine):
    name = "choices"
    binary = False

    def setup(self, cfg: Config, rng: random.Random) -> None:
        alphabet = list(cfg.alphabet)
        n = len(alphabet)
        space_p = max(0.0, min(1.0, cfg.space_prob))
        char_w = (1.0 - space_p) / max(1, n)
        self.population = alphabet + [" "]
        weights = [char_w] * n + [space_p]
        self.cum_weights = list(itertools.accumulate(weights))
        self.batch_size = max(1, cfg.batch_size)
        self.rng = rng

    def generate(self) -> str:
        return "".join(self.rng.choices(
            self.population, cum_weights=self.cum_weights, k=self.batch_size,
        ))


class _BytesEngineBase(_GenEngine):
    binary = True

    @staticmethod
    def supports(cfg: Config) -> bool:
        try:
            cfg.alphabet.encode("ascii")
        except UnicodeEncodeError:
            return False
        return len(cfg.alphabet) > 0

    def setup(self, cfg: Config, rng: random.Random) -> None:
        if not self.supports(cfg):
            raise ValueError(f"{self.name} requires an ASCII alphabet")
        alphabet = cfg.alphabet
        n = len(alphabet)
        space_p = max(0.0, min(1.0, cfg.space_prob))
        n_space = int(round(256 * space_p))
        n_non = 256 - n_space
        base = n_non // n
        extra = n_non - base * n
        table = bytearray(256)
        idx = 0
        for _ in range(n_space):
            table[idx] = 0x20  # ord(' ')
            idx += 1
        for i, ch in enumerate(alphabet):
            slots = base + (1 if i < extra else 0)
            b = ord(ch)
            for _ in range(slots):
                table[idx] = b
                idx += 1
        self.table = bytes(table)
        self.batch_size = max(1, cfg.batch_size)
        self.rng = rng

    def generate(self) -> bytes:
        raw = self.rng.randbytes(self.batch_size)
        return raw.translate(self.table)


class BytesEngine(_BytesEngineBase):
    """Default bytes engine: returns translated bytes for direct scanning."""
    name = "bytes"


class BytesSplitEngine(_BytesEngineBase):
    """Bytes engine that decodes to str so the worker can use ``str.split``.

    Kept for benchmarking. Direct byte scanning (``--engine bytes``) is
    faster on every workload we've measured.
    """
    name = "bytes-split"
    binary = False  # tells worker to use str-mode path

    def generate(self) -> str:
        return super().generate().decode("ascii")


def select_engine(cfg: Config) -> _GenEngine:
    requested = cfg.effective_engine
    if requested == "bytes":
        return BytesEngine()
    if requested == "bytes-split":
        return BytesSplitEngine()
    return ChoicesEngine()


# ---------------------------------------------------------------------- #
# Token scanners                                                         #
# ---------------------------------------------------------------------- #

def _scan_str(batch: str, prev_tail: str, word_set: set,
              min_len: int, max_len: int, carry: bool):
    """Tokenise a str batch, optionally carrying the trailing partial.

    Returns ``(valid_tokens, longest_token, tail, token_count)``.
    """
    if carry and prev_tail:
        batch = prev_tail + batch
    valid = []
    longest = ""
    token_count = 0
    if not batch:
        return valid, longest, "", 0

    if carry:
        # Pull off the trailing partial when the batch doesn't end on a space.
        if batch[-1] != " ":
            last_space = batch.rfind(" ")
            if last_space == -1:
                # Whole batch is one partial token.
                return valid, longest, batch, 0
            tail = batch[last_space + 1:]
            batch = batch[: last_space]
        else:
            tail = ""
    else:
        tail = ""

    for tok in batch.split():
        token_count += 1
        tlen = len(tok)
        if tlen < min_len or tlen > max_len:
            continue
        if tok in word_set:
            valid.append(tok)
            if tlen > len(longest):
                longest = tok
    return valid, longest, tail, token_count


def _scan_bytes(batch: bytes, prev_tail: bytes, word_set_bytes: set,
                min_len: int, max_len: int, carry: bool):
    """Tokenise a bytes batch.

    Uses ``bytes.split`` (C-fast, single allocation list) and decodes
    only the matching tokens. Skips the full-buffer ``decode`` that the
    older str path required.
    """
    if carry and prev_tail:
        batch = prev_tail + batch
    valid = []
    longest = ""
    if not batch:
        return valid, longest, b"", 0

    if carry:
        if batch[-1] != 0x20:
            last_space = batch.rfind(b" ")
            if last_space == -1:
                # Whole batch is one partial token; carry it.
                return valid, longest, bytes(batch), 0
            tail = bytes(batch[last_space + 1:])
            scan_buf = batch[: last_space]
        else:
            tail = b""
            scan_buf = batch
    else:
        tail = b""
        scan_buf = batch

    tokens = scan_buf.split()
    for tok in tokens:
        tlen = len(tok)
        if tlen < min_len or tlen > max_len:
            continue
        if tok in word_set_bytes:
            decoded = tok.decode("ascii")
            valid.append(decoded)
            if tlen > len(longest):
                longest = decoded
    return valid, longest, tail, len(tokens)


def worker_proc(wid: int,
                cfg: Config,
                word_set,
                result_q,
                stop_event) -> None:
    # Workers ignore SIGINT; main process coordinates shutdown via stop_event.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

    if cfg.seed is not None:
        rng_seed = derive(cfg.seed, "worker", wid)
        rng = random.Random(rng_seed)
    else:
        rng = random.Random()  # system entropy

    if not cfg.alphabet:
        return
    engine = select_engine(cfg)
    engine.setup(cfg, rng)

    binary = engine.binary
    if binary:
        # Defensive: any non-ASCII word in the lexicon could never match
        # ASCII random text anyway, so skip it rather than crash.
        word_set_bytes = set()
        for w in word_set:
            try:
                word_set_bytes.add(w.encode("ascii"))
            except UnicodeEncodeError:
                continue
    else:
        word_set_bytes = None
    min_len = max(1, cfg.min_token_length)
    max_len = max(min_len, cfg.max_token_length)
    carry = cfg.boundary_mode == "carry"

    local_chars = 0
    local_batches = 0
    local_tokens = 0
    local_valid: list[str] = []
    local_longest = ""
    local_valid_lost = 0
    local_queue_misses = 0
    tail_str = ""
    tail_bytes = b""

    last_flush = time.monotonic()
    FLUSH_INTERVAL = 0.25

    while not stop_event.is_set():
        batch = engine.generate()
        local_chars += engine.batch_size
        local_batches += 1

        if binary:
            new_valid, new_longest, tail_bytes, ntok = _scan_bytes(
                batch, tail_bytes, word_set_bytes, min_len, max_len, carry,
            )
        else:
            new_valid, new_longest, tail_str, ntok = _scan_str(
                batch, tail_str, word_set, min_len, max_len, carry,
            )
        local_tokens += ntok
        if new_valid:
            local_valid.extend(new_valid)
        if len(new_longest) > len(local_longest):
            local_longest = new_longest

        # Cap valid-word backlog so a stalled main process can't blow up
        # worker memory. Excess is counted, not silently dropped.
        if len(local_valid) > MAX_VALID_PER_MSG:
            excess = len(local_valid) - MAX_VALID_PER_MSG
            local_valid = local_valid[-MAX_VALID_PER_MSG:]
            local_valid_lost += excess

        now = time.monotonic()
        flush_due = (now - last_flush >= FLUSH_INTERVAL
                     or len(local_valid) >= MAX_VALID_PER_MSG // 2)
        if flush_due:
            msg = {
                "wid": wid,
                "chars": local_chars,
                "batches": local_batches,
                "tokens": local_tokens,
                "valid": local_valid,
                "longest": local_longest,
                "ts": now,
                "valid_lost": local_valid_lost,
                "queue_misses": local_queue_misses,
            }
            try:
                result_q.put(msg, timeout=1.0)
                # Successful put: reset all local state.
                local_chars = 0
                local_batches = 0
                local_tokens = 0
                local_valid = []
                local_longest = ""
                local_valid_lost = 0
                local_queue_misses = 0
                last_flush = now
            except queue_mod.Full:
                # Backpressure: keep counters, just count the miss.
                local_queue_misses += 1
                last_flush = now  # avoid retry storm

    # Final flush on shutdown.
    if (local_chars or local_valid or local_valid_lost
            or local_queue_misses):
        try:
            result_q.put({
                "wid": wid,
                "chars": local_chars,
                "batches": local_batches,
                "tokens": local_tokens,
                "valid": local_valid,
                "longest": local_longest,
                "ts": time.monotonic(),
                "valid_lost": local_valid_lost,
                "queue_misses": local_queue_misses,
            }, timeout=1.0)
        except queue_mod.Full:
            pass
