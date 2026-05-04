"""Runtime configuration. ``Config`` is the single source of truth that
flows from CLI parsing into every subsystem -- workers, scorer thresholds,
output paths, dashboard, etc.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

VALID_ENGINES = ("choices", "bytes", "bytes-split", "native")
VALID_SENTENCE_MODES = ("pool", "stream", "hybrid")
VALID_BOUNDARY_MODES = ("carry", "drop")
VALID_CHAPTER_MODES = ("bucket", "theme", "anthology")
VALID_DICTIONARY_PROFILES = ("fallback", "common", "balanced", "literary",
                              "strict")
VALID_LEXICON_MODES = ("discovered", "assisted", "curated")
VALID_NATIVE_COUNT_MODES = ("full", "top", "sampled", "none")
VALID_BENCHMARK_KINDS = ("pure", "end-to-end")
VALID_PHRASE_STRICTNESS = ("loose", "balanced", "strict")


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
    dictionary_profile: str = "fallback"  # see VALID_DICTIONARY_PROFILES
    lexicon_mode: str = "discovered"  # see VALID_LEXICON_MODES
    # Long-word bias (Phase 7D): boost content-word sampling weights by
    # length when above the preferred threshold.
    min_content_word_len: int = 1
    preferred_content_word_len: int = 4
    long_word_bias: float = 0.0   # 0 disables; 0.2 is a strong nudge
    # FOG gates (Phase 7E). 0/100 disables.
    min_fog: float = 0.0
    max_fog: float = 100.0
    # Phase 8E -- additional save gates. 0/0.0 disables each.
    min_coherence: int = 0
    min_semantic: int = 0
    min_imageability: int = 0
    min_interest: int = 0
    min_avg_word_len: float = 0.0
    min_avg_content_word_len: float = 0.0
    min_long_words: int = 0
    min_complex_words: int = 0
    # Phase 8D -- source-purity gates.
    min_discovered_ratio: float = 0.0
    min_discovered_content_words: int = 0
    # Phase 8H -- structural gates.
    reject_unknown_pos: bool = False
    require_real_clause: bool = False
    # Phase 8G -- proper-noun rejection in real-dictionary profiles.
    reject_proper_nouns: bool = True
    allow_geographic_names: bool = False
    # Phase 8F -- quality preset name (applied during parse_args).
    quality_preset: str | None = None
    # Phase 8B / 9B -- native counts emission.
    # native_count_mode: full | top | sampled | none
    native_counts_limit: int = 5000
    native_count_mode: str = "top"
    native_counts_min_freq: int = 1
    unsafe_no_discovered_counts: bool = False
    # Phase 9G -- final score weights.
    final_score_weights: tuple[float, ...] = ()  # empty = use defaults
    # Phase 9D -- phrase-aware grammar v2.
    grammar_builder_version: int = 2
    require_phrase_validity: bool = False
    phrase_strictness: str = "balanced"  # loose|balanced|strict
    # Phase 9H -- benchmark kind.
    benchmark_kind: str = "end-to-end"  # pure | end-to-end
    # Phase 10A -- collocation scorer.
    min_collocation: int = 0
    collocation_model: str | None = None
    # Phase 10B -- semantic role scorer.
    min_semantic_roles: int = 0
    metaphor_mode: str = "off"  # off | light | surreal
    reject_role_mismatch: bool = False
    # Phase 10C -- semantic generation.
    semantic_generation: bool = False
    semantic_generation_attempts: int = 32
    # Phase 10D -- adaptive builder.
    adaptive_builder: bool = False
    adaptive_window: int = 500
    min_strategy_weight: float = 0.02
    # Phase 10E -- rejection logging.
    log_rejections: int = 0
    rejections_jsonl: str | None = None
    # Phase 10H -- staged scoring.
    staged_scoring: bool = True
    score_all_candidates: bool = False
    # Native (Rust) engine threads; 0 means use cfg.workers.
    threads: int = 0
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
        if self.dictionary_profile not in VALID_DICTIONARY_PROFILES:
            errs.append(
                f"dictionary_profile must be one of "
                f"{VALID_DICTIONARY_PROFILES} (got {self.dictionary_profile!r})"
            )
        if self.lexicon_mode not in VALID_LEXICON_MODES:
            errs.append(
                f"lexicon_mode must be one of {VALID_LEXICON_MODES} "
                f"(got {self.lexicon_mode!r})"
            )
        if self.long_word_bias < 0:
            errs.append(
                f"long_word_bias must be >= 0 (got {self.long_word_bias})"
            )
        if not 0 <= self.min_fog <= 100:
            errs.append(f"min_fog must be in [0, 100] (got {self.min_fog})")
        if not 0 <= self.max_fog <= 100:
            errs.append(f"max_fog must be in [0, 100] (got {self.max_fog})")
        if self.max_fog < self.min_fog:
            errs.append(
                f"max_fog ({self.max_fog}) must be >= min_fog ({self.min_fog})"
            )
        if self.threads < 0:
            errs.append(f"threads must be >= 0 (got {self.threads})")
        # Phase 8E numeric gates.
        for name in ("min_coherence", "min_semantic", "min_imageability",
                     "min_interest"):
            v = getattr(self, name)
            if not 0 <= v <= 100:
                errs.append(f"{name} must be in [0, 100] (got {v})")
        for name in ("min_avg_word_len", "min_avg_content_word_len"):
            v = getattr(self, name)
            if v < 0:
                errs.append(f"{name} must be >= 0 (got {v})")
        for name in ("min_long_words", "min_complex_words",
                     "min_discovered_content_words"):
            v = getattr(self, name)
            if v < 0:
                errs.append(f"{name} must be >= 0 (got {v})")
        if not 0 <= self.min_discovered_ratio <= 1.0:
            errs.append(
                f"min_discovered_ratio must be in [0, 1] "
                f"(got {self.min_discovered_ratio})"
            )
        if self.native_counts_limit < 0:
            errs.append(
                f"native_counts_limit must be >= 0 "
                f"(got {self.native_counts_limit})"
            )
        if self.native_count_mode not in VALID_NATIVE_COUNT_MODES:
            errs.append(
                f"native_count_mode must be one of "
                f"{VALID_NATIVE_COUNT_MODES} "
                f"(got {self.native_count_mode!r})"
            )
        if self.native_counts_min_freq < 1:
            errs.append(
                f"native_counts_min_freq must be >= 1 "
                f"(got {self.native_counts_min_freq})"
            )
        # Phase 9B: discovered mode without counts is dishonest.
        if (self.lexicon_mode == "discovered"
                and self.native_count_mode == "none"
                and not self.unsafe_no_discovered_counts):
            errs.append(
                "lexicon_mode='discovered' with native_count_mode='none' "
                "would prevent the pool from learning anything; pass "
                "--unsafe-no-discovered-counts to allow it anyway."
            )
        if self.benchmark_kind not in VALID_BENCHMARK_KINDS:
            errs.append(
                f"benchmark_kind must be one of {VALID_BENCHMARK_KINDS} "
                f"(got {self.benchmark_kind!r})"
            )
        if self.phrase_strictness not in VALID_PHRASE_STRICTNESS:
            errs.append(
                f"phrase_strictness must be one of "
                f"{VALID_PHRASE_STRICTNESS} "
                f"(got {self.phrase_strictness!r})"
            )
        if self.grammar_builder_version not in (1, 2):
            errs.append(
                f"grammar_builder_version must be 1 or 2 "
                f"(got {self.grammar_builder_version})"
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

        - ``bytes``/``bytes-split`` require an ASCII alphabet; both fall
          back to ``choices`` otherwise.
        - ``native`` requires the compiled ``monkeys_native`` module to
          be importable; falls back to ``bytes`` otherwise.
        """
        if self.engine == "native":
            try:
                import monkeys_native  # type: ignore  # noqa: F401
                return "native"
            except ImportError:
                # Fall through to bytes resolution.
                if self.alphabet:
                    try:
                        self.alphabet.encode("ascii")
                        return "bytes"
                    except UnicodeEncodeError:
                        return "choices"
                return "choices"
        if self.engine in ("bytes", "bytes-split"):
            try:
                self.alphabet.encode("ascii")
            except UnicodeEncodeError:
                return "choices"
            if not self.alphabet:
                return "choices"
            return self.engine
        return self.engine
