"""Worker process and pluggable char-generation engines.

``ChoicesEngine`` uses ``random.Random.choices`` with cum_weights -- all
C internals, but each call materialises a Python list of ``batch_size``
single-char strings before ``''.join``.

``BytesEngine`` builds a 256-byte translate table once, then per batch
calls ``rng.randbytes(N)`` and ``bytes.translate`` to map random bytes
into ``[a-z]+space`` directly. Three large allocations vs ~batch_size
small ones -- markedly faster on hot loops. Tradeoff: per-letter
probability is rounded to 1/256 buckets, so for a 26-letter alphabet
the per-letter probability varies by up to one slot (~0.4 pp).

Worker contract:
- Generates random batches.
- Splits on whitespace; tokens straddling a batch boundary are dropped.
- Looks up tokens against the worker-local dictionary set.
- Sends only valid words back (not raw chars), keeping IPC small.
- Backpressure counts are attached to the next successful put rather
  than silently dropped.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp  # noqa: F401  -- "mp.Queue" used as a type hint
import queue as queue_mod
import random
import signal
import time

from .config import Config


class _GenEngine:
    name: str = "base"

    def setup(self, cfg: Config, rng: random.Random) -> None:
        raise NotImplementedError

    def generate(self) -> str:
        raise NotImplementedError


class ChoicesEngine(_GenEngine):
    name = "choices"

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


class BytesEngine(_GenEngine):
    name = "bytes"

    @staticmethod
    def supports(cfg: Config) -> bool:
        try:
            cfg.alphabet.encode("ascii")
        except UnicodeEncodeError:
            return False
        return len(cfg.alphabet) > 0

    def setup(self, cfg: Config, rng: random.Random) -> None:
        if not self.supports(cfg):
            raise ValueError("BytesEngine requires an ASCII alphabet")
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

    def generate(self) -> str:
        raw = self.rng.randbytes(self.batch_size)
        return raw.translate(self.table).decode("ascii")


def select_engine(cfg: Config) -> _GenEngine:
    requested = (cfg.engine or "choices").lower()
    if requested == "bytes":
        if BytesEngine.supports(cfg):
            return BytesEngine()
        # Fall through to choices if alphabet is non-ASCII.
    return ChoicesEngine()


def worker_proc(wid: int,
                cfg: Config,
                word_set: set[str],
                result_q,
                stop_event) -> None:
    # Workers ignore SIGINT; main process coordinates shutdown via stop_event.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

    if cfg.seed is not None:
        rng = random.Random(cfg.seed ^ (wid + 1))
    else:
        rng = random.Random()  # system entropy

    if not cfg.alphabet:
        return
    engine = select_engine(cfg)
    engine.setup(cfg, rng)

    batch_size = max(1, cfg.batch_size)
    min_len = max(1, cfg.min_token_length)
    max_len = max(min_len, cfg.max_token_length)

    local_chars = 0
    local_batches = 0
    local_tokens = 0
    local_valid: list[str] = []
    local_longest = ""
    pending_dropped_chars = 0
    pending_dropped_batches = 0
    pending_dropped_tokens = 0
    pending_dropped_valid = 0
    pending_dropped_msgs = 0
    last_flush = time.monotonic()
    FLUSH_INTERVAL = 0.25

    while not stop_event.is_set():
        batch = engine.generate()
        local_chars += batch_size
        local_batches += 1

        for tok in batch.split():
            local_tokens += 1
            tlen = len(tok)
            if tlen < min_len or tlen > max_len:
                continue
            if tok in word_set:
                local_valid.append(tok)
                if tlen > len(local_longest):
                    local_longest = tok

        now = time.monotonic()
        if now - last_flush >= FLUSH_INTERVAL or len(local_valid) >= 200:
            msg = {
                "wid": wid,
                "chars": local_chars,
                "batches": local_batches,
                "tokens": local_tokens,
                "valid": local_valid,
                "longest": local_longest,
                "ts": now,
                "dropped_chars": pending_dropped_chars,
                "dropped_batches": pending_dropped_batches,
                "dropped_tokens": pending_dropped_tokens,
                "dropped_valid": pending_dropped_valid,
                "dropped_msgs": pending_dropped_msgs,
            }
            try:
                result_q.put(msg, timeout=1.0)
                pending_dropped_chars = 0
                pending_dropped_batches = 0
                pending_dropped_tokens = 0
                pending_dropped_valid = 0
                pending_dropped_msgs = 0
            except queue_mod.Full:
                pending_dropped_chars += local_chars
                pending_dropped_batches += local_batches
                pending_dropped_tokens += local_tokens
                pending_dropped_valid += len(local_valid)
                pending_dropped_msgs += 1
            local_chars = 0
            local_batches = 0
            local_tokens = 0
            local_valid = []
            local_longest = ""
            last_flush = now

    if (local_chars or local_valid or pending_dropped_chars
            or pending_dropped_msgs):
        try:
            result_q.put({
                "wid": wid,
                "chars": local_chars,
                "batches": local_batches,
                "tokens": local_tokens,
                "valid": local_valid,
                "longest": local_longest,
                "ts": time.monotonic(),
                "dropped_chars": pending_dropped_chars,
                "dropped_batches": pending_dropped_batches,
                "dropped_tokens": pending_dropped_tokens,
                "dropped_valid": pending_dropped_valid,
                "dropped_msgs": pending_dropped_msgs,
            }, timeout=1.0)
        except queue_mod.Full:
            pass
