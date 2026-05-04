"""Module entrypoint: ``python -m monkeys``."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import string
import sys

from .config import Config
from .presets import VALID_PRESETS, apply_preset
from .runtime import run


def _explicitly_set_fields(argv: list[str]) -> set[str]:
    """Walk argv and return the dest names of every long flag that
    appeared. Used by apply_preset so explicit CLI flags always
    override preset values.
    """
    out: set[str] = set()
    for a in argv:
        if a.startswith("--"):
            name = a.split("=", 1)[0][2:]
            out.add(name.replace("-", "_"))
    return out


def parse_args(argv: list[str]) -> Config:
    p = argparse.ArgumentParser(
        prog="monkeys",
        description="Million monkeys at typewriters: random text -> real "
                    "words -> scored sentences -> chapters. Pegs CPU and "
                    "prints a live dashboard.",
    )
    p.add_argument("--workers", type=int, default=0,
                   help="number of worker processes (default: cpu_count())")
    p.add_argument("--batch-size", type=int, default=100_000,
                   help="characters generated per batch per worker")
    p.add_argument("--space-prob", type=float, default=0.18,
                   help="probability of a space character (0..1, default 0.18)")
    p.add_argument("--dictionary", type=str, default=None,
                   help="path to a newline word list; tries system paths if omitted")
    p.add_argument("--save-threshold", type=int, default=70,
                   help="minimum grammar score to save (0..100, default 70)")
    p.add_argument("--readability-threshold", type=int, default=65,
                   help="minimum readability score to save (0..100, default 65)")
    p.add_argument("--sentences-per-chapter", type=int, default=12,
                   help="sentences per chapter before it closes (default 12)")
    p.add_argument("--chapter-output", type=str, default="chapters.md",
                   help="path to chapters Markdown")
    p.add_argument("--chapter-jsonl", type=str, default="chapters.jsonl",
                   help="path to chapters JSONL")
    p.add_argument("--max-word-pool", type=int, default=50_000,
                   help="max unique words held in main-process pool")
    p.add_argument("--sentence-attempts-per-tick", type=int, default=12,
                   help="sentence build attempts each refresh tick")
    p.add_argument("--refresh-rate", type=float, default=8.0,
                   help="dashboard refreshes per second")
    p.add_argument("--alphabet", type=str, default=string.ascii_lowercase,
                   help="character set used for generation (default a-z)")
    p.add_argument("--min-token-length", type=int, default=1,
                   help="minimum candidate token length")
    p.add_argument("--max-token-length", type=int, default=18,
                   help="maximum candidate token length")
    p.add_argument("--output", type=str, default="monkey_sentences.txt",
                   help="path to txt output")
    p.add_argument("--jsonl", type=str, default="monkey_sentences.jsonl",
                   help="path to jsonl output")
    p.add_argument("--append", action="store_true",
                   help="append to existing output files instead of replacing them")
    p.add_argument("--run-dir", type=str, default=None,
                   help="create a timestamped subdirectory under this path "
                        "and write all outputs there")
    p.add_argument("--engine", type=str, default="bytes",
                   choices=["choices", "bytes", "bytes-split", "native"],
                   help="char generation engine (default: bytes). "
                        "'native' requires the optional Rust extension "
                        "and falls back to 'bytes' if not built.")
    p.add_argument("--threads", type=int, default=0,
                   help="thread count for the native engine "
                        "(0 = match --workers)")
    p.add_argument("--native-counts-limit", type=int, default=5000,
                   help="cap on unique valid-word counts returned per "
                        "native shard (0 = unlimited)")
    p.add_argument("--native-count-mode", type=str, default="top",
                   choices=["full", "top", "sampled", "none"],
                   help="how the native engine reports valid-word counts "
                        "back to Python (default: top)")
    p.add_argument("--unsafe-no-discovered-counts", action="store_true",
                   help="allow lexicon_mode=discovered with "
                        "native_count_mode=none (intentionally pointless)")
    p.add_argument("--benchmark-kind", type=str, default="end-to-end",
                   choices=["pure", "end-to-end"],
                   help="benchmark scope: 'pure' skips scoring/saving for "
                        "raw-engine speed; 'end-to-end' runs the full "
                        "pipeline (default).")
    p.add_argument("--require-phrase-validity", action="store_true",
                   help="enable phrase-level validation as a save gate")
    p.add_argument("--phrase-strictness", type=str, default="balanced",
                   choices=["loose", "balanced", "strict"],
                   help="how aggressively phrase rules reject candidates")
    p.add_argument("--grammar-builder-version", type=int, default=2,
                   choices=[1, 2],
                   help="sentence-builder grammar version "
                        "(2 = phrase-aware, default)")
    p.add_argument("--dictionary-profile", type=str, default="fallback",
                   choices=["fallback", "common", "balanced", "literary",
                            "strict"],
                   help="real-dictionary profile (default: fallback). "
                        "common/balanced/literary/strict require wordfreq.")
    p.add_argument("--lexicon-mode", type=str, default="discovered",
                   choices=["discovered", "assisted", "curated"],
                   help="how the sentence builder draws on the lexicon. "
                        "discovered: pure simulation (default). "
                        "assisted: pre-seed pool from lexicon. "
                        "curated: pool is the lexicon.")
    p.add_argument("--min-content-word-len", type=int, default=1,
                   help="minimum length for content-word sampling")
    p.add_argument("--preferred-content-word-len", type=int, default=4,
                   help="content-word length above which long-word-bias kicks in")
    p.add_argument("--long-word-bias", type=float, default=0.0,
                   help="0..2-ish. Multiplier on content-word weights for "
                        "tokens longer than --preferred-content-word-len. "
                        "0 disables (default).")
    p.add_argument("--min-fog", type=float, default=0.0,
                   help="minimum Gunning Fog score to save (0 disables)")
    p.add_argument("--max-fog", type=float, default=100.0,
                   help="maximum Gunning Fog score to save (100 disables)")
    p.add_argument("--benchmark", action="store_true",
                   help="run for --seconds then auto-stop and print stats")
    p.add_argument("--seconds", dest="benchmark_seconds", type=float, default=10.0,
                   help="benchmark duration in seconds (default: 10)")
    p.add_argument("--sentence-mode", type=str, default="pool",
                   choices=["pool", "stream", "hybrid"],
                   help="sentence sourcing mode (default: pool)")
    p.add_argument("--boundary-mode", type=str, default="carry",
                   choices=["carry", "drop"],
                   help="how to handle tokens straddling batch boundaries "
                        "(default: carry)")
    p.add_argument("--chapter-mode", type=str, default="bucket",
                   choices=["bucket", "theme", "anthology"],
                   help="how to bucket saved sentences into chapters "
                        "(default: bucket)")
    p.add_argument("--no-rich", action="store_true",
                   help="disable rich UI; use plain text")
    p.add_argument("--quiet", action="store_true",
                   help="silence the dashboard; still saves output")
    p.add_argument("--seed", type=int, default=None,
                   help="seed for worker RNGs (deterministic across runs)")
    p.add_argument("--quality-preset", type=str, default=None,
                   choices=list(VALID_PRESETS),
                   help="apply a curated bundle of save-gate values "
                        "(fast/balanced/prose/strict/literary). Explicit "
                        "CLI flags override preset values.")
    p.add_argument("--min-coherence", type=int, default=0,
                   help="minimum coherence score to save (0..100)")
    p.add_argument("--min-semantic", type=int, default=0,
                   help="minimum semantic score to save (0..100)")
    p.add_argument("--min-imageability", type=int, default=0,
                   help="minimum imageability score to save (0..100)")
    p.add_argument("--min-interest", type=int, default=0,
                   help="minimum interest score to save (0..100)")
    p.add_argument("--min-avg-word-len", type=float, default=0.0,
                   help="minimum average word length per saved sentence")
    p.add_argument("--min-avg-content-word-len", type=float, default=0.0,
                   help="minimum average content-word length per saved sentence")
    p.add_argument("--min-long-words", type=int, default=0,
                   help="minimum count of words >= 7 chars in a saved sentence")
    p.add_argument("--min-complex-words", type=int, default=0,
                   help="minimum count of 3+-syllable words in a saved sentence")
    p.add_argument("--min-discovered-ratio", type=float, default=0.0,
                   help="minimum ratio of discovered (vs seeded) words to save")
    p.add_argument("--min-discovered-content-words", type=int, default=0,
                   help="minimum number of discovered content words to save")
    p.add_argument("--reject-unknown-pos", action="store_true",
                   help="reject candidates that contain UNK-tagged tokens")
    p.add_argument("--require-real-clause", action="store_true",
                   help="apply clause.clause_violations to gate saves")
    p.add_argument("--allow-geographic-names", action="store_true",
                   help="keep proper-noun place + person names from "
                        "wordfreq (default: filter them out)")
    p.add_argument("--min-collocation", type=int, default=0,
                   help="minimum collocation_score to save (0..100)")
    p.add_argument("--min-semantic-roles", type=int, default=0,
                   help="minimum semantic_role_score to save (0..100)")
    p.add_argument("--collocation-model", type=str, default=None,
                   help="optional JSONL bigram model path")
    p.add_argument("--metaphor-mode", type=str, default="off",
                   choices=["off", "light", "surreal"],
                   help="how forgiving the semantic-role scorer is")
    p.add_argument("--semantic-generation", action="store_true",
                   help="have the builder prefer role-compatible word picks")
    p.add_argument("--log-rejections", type=int, default=0,
                   help="capture up to N rejected candidates with reasons")
    p.add_argument("--rejections-jsonl", type=str, default=None,
                   help="path for rejection log (default <output>.rejections.jsonl)")
    args = p.parse_args(argv)
    explicit = _explicitly_set_fields(argv)
    apply_preset(args, args.quality_preset, explicit)
    return Config(
        workers=args.workers,
        batch_size=args.batch_size,
        space_prob=args.space_prob,
        dictionary=args.dictionary,
        save_threshold=args.save_threshold,
        readability_threshold=args.readability_threshold,
        max_word_pool=args.max_word_pool,
        sentence_attempts_per_tick=args.sentence_attempts_per_tick,
        refresh_rate=args.refresh_rate,
        alphabet=args.alphabet,
        min_token_length=args.min_token_length,
        max_token_length=args.max_token_length,
        output=args.output,
        jsonl=args.jsonl,
        chapter_output=args.chapter_output,
        chapter_jsonl=args.chapter_jsonl,
        sentences_per_chapter=args.sentences_per_chapter,
        append=args.append,
        run_dir=args.run_dir,
        engine=args.engine,
        benchmark=args.benchmark,
        benchmark_seconds=args.benchmark_seconds,
        sentence_mode=args.sentence_mode,
        boundary_mode=args.boundary_mode,
        chapter_mode=args.chapter_mode,
        dictionary_profile=args.dictionary_profile,
        lexicon_mode=args.lexicon_mode,
        min_content_word_len=args.min_content_word_len,
        preferred_content_word_len=args.preferred_content_word_len,
        long_word_bias=args.long_word_bias,
        min_fog=args.min_fog,
        max_fog=args.max_fog,
        threads=args.threads,
        native_counts_limit=args.native_counts_limit,
        native_count_mode=args.native_count_mode,
        unsafe_no_discovered_counts=args.unsafe_no_discovered_counts,
        benchmark_kind=args.benchmark_kind,
        require_phrase_validity=args.require_phrase_validity,
        phrase_strictness=args.phrase_strictness,
        grammar_builder_version=args.grammar_builder_version,
        min_coherence=args.min_coherence,
        min_semantic=args.min_semantic,
        min_imageability=args.min_imageability,
        min_interest=args.min_interest,
        min_avg_word_len=args.min_avg_word_len,
        min_avg_content_word_len=args.min_avg_content_word_len,
        min_long_words=args.min_long_words,
        min_complex_words=args.min_complex_words,
        min_discovered_ratio=args.min_discovered_ratio,
        min_discovered_content_words=args.min_discovered_content_words,
        reject_unknown_pos=args.reject_unknown_pos,
        require_real_clause=args.require_real_clause,
        allow_geographic_names=args.allow_geographic_names,
        quality_preset=args.quality_preset,
        min_collocation=args.min_collocation,
        min_semantic_roles=args.min_semantic_roles,
        collocation_model=args.collocation_model,
        metaphor_mode=args.metaphor_mode,
        semantic_generation=args.semantic_generation,
        log_rejections=args.log_rejections,
        rejections_jsonl=args.rejections_jsonl,
        no_rich=args.no_rich,
        quiet=args.quiet,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv if argv is not None else sys.argv[1:])
    try:
        cfg.validate()
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    run(cfg)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
