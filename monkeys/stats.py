"""Stats containers and rate metering.

``WorkerStats`` is per-worker (mirrored in main process). ``GlobalStats``
holds the aggregated counters shown in the dashboard and final report.
``RateMeter`` is a sliding-window throughput estimator.
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field


@dataclass
class WorkerStats:
    wid: int
    batches: int = 0
    chars: int = 0
    tokens: int = 0
    valid: int = 0
    chars_per_sec: float = 0.0
    last_update: float = 0.0
    last_total_chars: int = 0
    last_total_chars_time: float = 0.0


@dataclass
class GlobalStats:
    start_time: float = field(default_factory=time.monotonic)
    total_chars: int = 0
    total_batches: int = 0
    total_tokens: int = 0
    total_valid: int = 0
    # Backpressure: only valid-word string payloads can be lost (when the
    # worker's local buffer overflows during sustained queue pressure).
    # Generated counters never drop -- they wait for the next put.
    valid_lost: int = 0
    queue_misses: int = 0
    candidate_sentences: int = 0
    readability_passes: int = 0
    plausible_sentences: int = 0
    strong_sentences: int = 0
    saved_sentences: int = 0
    duplicate_sentences: int = 0
    longest_word: str = ""
    best_sentence: str = ""
    best_score: int = 0
    best_classification: str = ""
    best_read_sentence: str = ""
    best_read_score: int = 0
    best_read_grammar: int = 0
    best_read_classification: str = ""
    chapters_written: int = 0

    @property
    def runtime(self) -> float:
        return time.monotonic() - self.start_time


class RateMeter:
    """Sliding-window throughput estimator.

    Tradeoff: keeps a small bounded deque per metric -> O(1) amortised
    add. Window is in seconds; rate() returns events/sec measured across
    points still inside the window.
    """

    __slots__ = ("window", "points", "total")

    def __init__(self, window: float = 5.0) -> None:
        self.window = window
        self.points: collections.deque[tuple[float, int]] = collections.deque(maxlen=2048)
        self.total = 0

    def add(self, n: int) -> None:
        if n <= 0:
            return
        self.total += n
        now = time.monotonic()
        self.points.append((now, self.total))
        cutoff = now - self.window
        while self.points and self.points[0][0] < cutoff:
            self.points.popleft()

    def rate(self) -> float:
        if len(self.points) < 2:
            return 0.0
        t0, n0 = self.points[0]
        t1, n1 = self.points[-1]
        dt = t1 - t0
        if dt <= 0:
            return 0.0
        return (n1 - n0) / dt
