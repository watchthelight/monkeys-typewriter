"""Runtime configuration. ``Config`` is the single source of truth that
flows from CLI parsing into every subsystem -- workers, scorer thresholds,
output paths, dashboard, etc.
"""

from __future__ import annotations

import string
from dataclasses import dataclass


@dataclass
class Config:
    workers: int = 0  # 0 means autodetect
    batch_size: int = 100_000
    space_prob: float = 0.18
    dictionary: str | None = None
    save_threshold: int = 70
    readability_threshold: int = 65
    max_word_pool: int = 50_000
    sentence_attempts_per_tick: int = 12
    refresh_rate: float = 8.0
    alphabet: str = string.ascii_lowercase
    min_token_length: int = 1
    max_token_length: int = 18
    output: str = "monkey_sentences.txt"
    jsonl: str = "monkey_sentences.jsonl"
    chapter_output: str = "chapters.md"
    chapter_jsonl: str = "chapters.jsonl"
    sentences_per_chapter: int = 12
    append: bool = False
    run_dir: str | None = None  # if set, a timestamped subdir is created
    engine: str = "bytes"  # "choices" or "bytes" (auto-falls back to choices)
    benchmark: bool = False
    benchmark_seconds: float = 10.0
    sentence_mode: str = "pool"  # "pool" | "stream" | "hybrid"
    no_rich: bool = False
    quiet: bool = False
    seed: int | None = None
