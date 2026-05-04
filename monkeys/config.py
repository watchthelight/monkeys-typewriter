"""Runtime configuration. ``Config`` is the single source of truth that
flows from CLI parsing into every subsystem -- workers, scorer thresholds,
output paths, dashboard, etc.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

VALID_ENGINES = ("choices", "bytes", "bytes-split")
VALID_SENTENCE_MODES = ("pool", "stream", "hybrid")
VALID_BOUNDARY_MODES = ("carry", "drop")
VALID_CHAPTER_MODES = ("bucket", "theme", "anthology")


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
    engine: str = "bytes"  # "choices" | "bytes" | "bytes-split"
    benchmark: bool = False
    benchmark_seconds: float = 10.0
    sentence_mode: str = "pool"  # "pool" | "stream" | "hybrid"
    boundary_mode: str = "carry"  # "carry" | "drop" -- token boundary handling
    chapter_mode: str = "bucket"  # "bucket" | "theme" | "anthology"
    no_rich: bool = False
    quiet: bool = False
    seed: int | None = None

    def validate(self) -> None:
        """Reject invalid configurations early. Raises ValueError."""
        errs: list[str] = []
        if self.workers < 0:
            errs.append(f"workers must be >= 0 (got {self.workers})")
        if self.batch_size <= 0:
            errs.append(f"batch_size must be > 0 (got {self.batch_size})")
        if not 0.0 <= self.space_prob <= 1.0:
            errs.append(f"space_prob must be in [0, 1] (got {self.space_prob})")
        if not 0 <= self.save_threshold <= 100:
            errs.append(
                f"save_threshold must be in [0, 100] (got {self.save_threshold})"
            )
        if not 0 <= self.readability_threshold <= 100:
            errs.append(
                f"readability_threshold must be in [0, 100] "
                f"(got {self.readability_threshold})"
            )
        if self.max_word_pool < 1:
            errs.append(
                f"max_word_pool must be >= 1 (got {self.max_word_pool})"
            )
        if self.sentence_attempts_per_tick < 0:
            errs.append(
                f"sentence_attempts_per_tick must be >= 0 "
                f"(got {self.sentence_attempts_per_tick})"
            )
        if self.refresh_rate <= 0:
            errs.append(
                f"refresh_rate must be > 0 (got {self.refresh_rate})"
            )
        if self.benchmark_seconds <= 0:
            errs.append(
                f"benchmark_seconds must be > 0 (got {self.benchmark_seconds})"
            )
        if not self.alphabet:
            errs.append("alphabet must be non-empty")
        if self.min_token_length < 1:
            errs.append(
                f"min_token_length must be >= 1 (got {self.min_token_length})"
            )
        if self.max_token_length < self.min_token_length:
            errs.append(
                f"max_token_length ({self.max_token_length}) must be >= "
                f"min_token_length ({self.min_token_length})"
            )
        if self.sentences_per_chapter < 1:
            errs.append(
                f"sentences_per_chapter must be >= 1 "
                f"(got {self.sentences_per_chapter})"
            )
        if self.engine not in VALID_ENGINES:
            errs.append(
                f"engine must be one of {VALID_ENGINES} (got {self.engine!r})"
            )
        if self.sentence_mode not in VALID_SENTENCE_MODES:
            errs.append(
                f"sentence_mode must be one of {VALID_SENTENCE_MODES} "
                f"(got {self.sentence_mode!r})"
            )
        if self.boundary_mode not in VALID_BOUNDARY_MODES:
            errs.append(
                f"boundary_mode must be one of {VALID_BOUNDARY_MODES} "
                f"(got {self.boundary_mode!r})"
            )
        if self.chapter_mode not in VALID_CHAPTER_MODES:
            errs.append(
                f"chapter_mode must be one of {VALID_CHAPTER_MODES} "
                f"(got {self.chapter_mode!r})"
            )
        for name in ("output", "jsonl", "chapter_output", "chapter_jsonl"):
            if not getattr(self, name):
                errs.append(f"{name} must be a non-empty path")
        if errs:
            raise ValueError(
                "Config validation failed:\n  - " + "\n  - ".join(errs)
            )

    @property
    def effective_engine(self) -> str:
        """Engine that will actually be used given the configured alphabet.

        ``bytes`` and ``bytes-split`` require an ASCII alphabet; both fall
        back to ``choices`` otherwise.
        """
        if self.engine in ("bytes", "bytes-split"):
            try:
                self.alphabet.encode("ascii")
            except UnicodeEncodeError:
                return "choices"
            if not self.alphabet:
                return "choices"
            return self.engine
        return self.engine
