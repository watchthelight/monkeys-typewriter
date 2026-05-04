"""Native (Rust + Rayon) runtime path.

Bypasses Python multiprocessing. The Rust extension owns the hot loop
(generate, translate, tokenise, dictionary lookup) and runs it across
``cfg.threads`` Rayon worker threads with the GIL released. Python
loops in shards small enough that the dashboard stays responsive, and
between shards updates the pool, builds sentences, and saves output.

This module is imported lazily by ``runtime.run`` only when
``cfg.effective_engine == "native"``.
"""

from __future__ import annotations

import collections
import datetime as _dt
import itertools
import os
import random
import signal
import sys
import time
from pathlib import Path

from .config import Config
from .dashboard import (
    Dashboard,
)
from .dictionary import DictionaryLoader
from .lexicon import build_lexicon
from .output import ChapterAccumulator, ResultSaver
from .pos import POSGuesser
from .scoring import (
    CoherenceScorer,
    GrammarScorer,
    ImageabilityScorer,
    NoveltyScorer,
    ReadabilityScorer,
    SemanticScorer,
    annotate_source_purity,
    compute_interest,
    compute_lexical_metrics,
)
from .seeding import derive
from .sentence_builder import SentenceBuilder
from .stats import GlobalStats, RateMeter, WorkerStats
from .word_pool import WordPool

try:
    from rich.live import Live  # type: ignore
except ImportError:  # pragma: no cover
    Live = None  # type: ignore


def _build_translate_table(alphabet: str, space_prob: float) -> bytes:
    """Same layout as workers.BytesEngine -- shared definition would be
    nicer, but the Rust side wants exactly this 256-byte table."""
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


def run_native(cfg: Config) -> None:
    import monkeys_native  # type: ignore

    if cfg.workers <= 0:
        cfg.workers = max(1, os.cpu_count() or 1)
    threads = cfg.threads if cfg.threads > 0 else cfg.workers

    # Optional run-dir rebase, mirrors runtime.run.
    if cfg.run_dir:
        ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        base = Path(cfg.run_dir) / f"run-{ts}"
        base.mkdir(parents=True, exist_ok=True)
        cfg.output = str(base / Path(cfg.output).name)
        cfg.jsonl = str(base / Path(cfg.jsonl).name)
        cfg.chapter_output = str(base / Path(cfg.chapter_output).name)
        cfg.chapter_jsonl = str(base / Path(cfg.chapter_jsonl).name)

    # Native engine still wants a real lexicon. fallback profile is fine
    # but we always build to centralise handling.
    if cfg.dictionary_profile == "fallback" and not cfg.dictionary:
        word_set, dict_source = DictionaryLoader.load(
            cfg.dictionary, cfg.min_token_length, cfg.max_token_length,
        )
        lex = None
        syllables: dict[str, int] = {}
    else:
        lex = build_lexicon(
            profile=cfg.dictionary_profile,
            min_len=cfg.min_token_length,
            max_len=cfg.max_token_length,
            user_dict=cfg.dictionary,
        )
        word_set = lex.words
        dict_source = (
            f"profile={lex.profile} sources={'+'.join(lex.sources)}"
        )
        syllables = lex.syllables

    # ASCII-only bytes view for the Rust dictionary.
    dict_words: list[bytes] = []
    for w in word_set:
        try:
            dict_words.append(w.encode("ascii"))
        except UnicodeEncodeError:
            continue

    if not cfg.quiet:
        print(f"[monkeys] dictionary: {dict_source} ({len(word_set):,} words)",
              file=sys.stderr)
        print(
            f"[monkeys] engine: native   threads: {threads}   "
            f"batch_size: {cfg.batch_size:,}   space_prob: {cfg.space_prob}"
            f"   boundary: {cfg.boundary_mode}   lexicon: {cfg.lexicon_mode}",
            file=sys.stderr,
        )

    table = _build_translate_table(cfg.alphabet, cfg.space_prob)

    # Main-process state. WorkerStats keyed by thread id (synthesised).
    gs = GlobalStats()
    worker_stats: dict[int, WorkerStats] = {
        i: WorkerStats(wid=i) for i in range(threads)
    }
    pos = POSGuesser()
    pool = WordPool(
        cfg.max_word_pool, pos,
        long_word_bias=cfg.long_word_bias,
        preferred_word_len=cfg.preferred_content_word_len,
    )
    if lex is not None and cfg.lexicon_mode in ("assisted", "curated"):
        seed_count = 4 if cfg.lexicon_mode == "curated" else 1
        if seed_count == 1:
            pool.add_many(list(lex.words), source="seeded")
        else:
            pool.add_many(list(lex.words) * seed_count, source="seeded")

    if cfg.seed is not None:
        builder_rng = random.Random(derive(cfg.seed, "builder", 0))
    else:
        builder_rng = random.Random()
    builder = SentenceBuilder(pool, pos, builder_rng)
    saver = ResultSaver(cfg.output, cfg.jsonl, append=cfg.append)
    chapters = ChapterAccumulator(
        cfg.sentences_per_chapter, cfg.chapter_output, cfg.chapter_jsonl, pos,
        append=cfg.append, mode=cfg.chapter_mode,
    )
    rates: dict[str, RateMeter] = {
        "chars": RateMeter(5.0),
        "tokens": RateMeter(5.0),
        "valid": RateMeter(5.0),
        "sent": RateMeter(5.0),
        "saved": RateMeter(10.0),
    }
    recent_sents: collections.deque = collections.deque(maxlen=20)
    dashboard = Dashboard(cfg, gs, worker_stats, pool, rates, recent_sents,
                          chapters)

    # Native shard sizing: pick batches_per_thread so each shard runs in
    # roughly 100ms. With ~4 GB/s/thread and 100k batch we want about
    # 4 * 1024**3 / 100_000 / 10 ~= 4000 batches/sec/thread, so 100ms ~
    # 400 batches at 1 thread. Scale down per-thread as threads grow so
    # total wall time per shard stays ~constant.
    base_shard_batches = max(20, int(40_000 / max(1, cfg.batch_size // 1000)))

    # Master seed for native shards. Each shard increments a counter so
    # successive calls don't repeat.
    base_seed = cfg.seed if cfg.seed is not None else int(time.time() * 1e6) & 0xFFFFFFFF
    shard_counter = itertools.count()

    def attempt_sentences() -> None:
        for _ in range(cfg.sentence_attempts_per_tick):
            cand = builder.build()
            if cand is None:
                return
            cand.score = GrammarScorer.score(cand)
            cand.read_score = ReadabilityScorer.score(cand)
            cand.coherence_score = CoherenceScorer.score(cand)
            cand.novelty_score = NoveltyScorer.score(cand, pool.counts)
            cand.semantic_score = SemanticScorer.score(cand)
            cand.imageability_score = ImageabilityScorer.score(cand)
            annotate_source_purity(cand, pool.discovered, cfg.lexicon_mode)
            metrics = compute_lexical_metrics(cand, syllables)
            cand.fog_score = metrics["fog_score"]
            cand.avg_word_len = metrics["avg_word_len"]
            cand.avg_content_word_len = metrics["avg_content_word_len"]
            cand.long_word_count = metrics["long_word_count"]
            cand.complex_word_count = metrics["complex_word_count"]
            cand.interest_score = compute_interest(
                cand.score, cand.read_score,
                cand.coherence_score, cand.novelty_score,
                cand.semantic_score, cand.imageability_score,
            )
            cand.classification = GrammarScorer.classify(cand.score)
            cand.rendered = GrammarScorer.render(cand.words)
            gs.candidate_sentences += 1
            rates["sent"].add(1)

            if cand.classification == "plausible_sentence":
                gs.plausible_sentences += 1
            elif cand.classification == "strong_sentence":
                gs.strong_sentences += 1
                gs.plausible_sentences += 1
            if cand.read_score >= cfg.readability_threshold:
                gs.readability_passes += 1

            if cand.score > gs.best_score:
                gs.best_score = cand.score
                gs.best_sentence = cand.rendered
                gs.best_classification = cand.classification

            fog_ok = cfg.min_fog <= cand.fog_score <= cfg.max_fog
            if (fog_ok and cand.score >= cfg.save_threshold
                    and cand.read_score >= cfg.readability_threshold):
                if saver.save(cand, gs, threads):
                    gs.saved_sentences += 1
                    rates["saved"].add(1)
                    recent_sents.append(
                        (cand.rendered, cand.score, cand.read_score,
                         cand.classification)
                    )
                    if cand.read_score > gs.best_read_score:
                        gs.best_read_score = cand.read_score
                        gs.best_read_grammar = cand.score
                        gs.best_read_sentence = cand.rendered
                        gs.best_read_classification = cand.classification
                    if chapters.add(cand.rendered, cand.score, cand.read_score,
                                    cand.classification, cand.words,
                                    cand.interest_score):
                        gs.chapters_written = chapters.chapter_count
                else:
                    gs.duplicate_sentences += 1

    interrupted = False
    if hasattr(signal, "SIGBREAK"):
        def _sigbreak_handler(signum, frame):
            raise KeyboardInterrupt()
        try:
            signal.signal(signal.SIGBREAK, _sigbreak_handler)
        except (ValueError, OSError):
            pass

    # Reset clock now that startup is complete.
    gs.start_time = time.monotonic()
    bench_deadline = (gs.start_time + cfg.benchmark_seconds
                      if cfg.benchmark else None)

    def bench_done() -> bool:
        return bench_deadline is not None and time.monotonic() >= bench_deadline

    def run_one_shard() -> None:
        i = next(shard_counter)
        seed = (base_seed * 1_000_003 + i) & 0xFFFFFFFFFFFFFFFF
        t0 = time.monotonic()
        res = monkeys_native.scan_batches(
            seed=seed,
            batch_size=cfg.batch_size,
            batches_per_thread=base_shard_batches,
            threads=threads,
            table=list(table),
            dict_words=dict_words,
            min_len=cfg.min_token_length,
            max_len=cfg.max_token_length,
            boundary_carry=cfg.boundary_mode == "carry",
            recent_cap=200,
        )
        dt = max(1e-6, time.monotonic() - t0)
        gs.total_chars += res["chars"]
        gs.total_batches += res["batches"]
        gs.total_tokens += res["tokens"]
        gs.total_valid += res["valid"]
        rates["chars"].add(res["chars"])
        rates["tokens"].add(res["tokens"])
        rates["valid"].add(res["valid"])
        # Distribute synthesised stats evenly across the worker rows.
        per_t_chars = res["chars"] // max(1, threads)
        per_t_batches = res["batches"] // max(1, threads)
        for ws in worker_stats.values():
            ws.chars += per_t_chars
            ws.batches += per_t_batches
            ws.tokens += res["tokens"] // max(1, threads)
            ws.valid += res["valid"] // max(1, threads)
            ws.last_update = time.monotonic()
            ws.chars_per_sec = per_t_chars / dt
        recent = res.get("recent") or []
        if recent:
            pool.add_many(recent)
            longest = max(recent, key=len, default="")
            if len(longest) > len(gs.longest_word):
                gs.longest_word = longest

    try:
        if dashboard.use_rich and Live is not None:
            with Live(dashboard.render_layout(),
                      console=dashboard.console,
                      refresh_per_second=cfg.refresh_rate,
                      screen=False, transient=False) as live:
                while True:
                    run_one_shard()
                    attempt_sentences()
                    live.update(dashboard.render_layout())
                    if bench_done():
                        break
        elif cfg.quiet:
            while True:
                run_one_shard()
                attempt_sentences()
                if bench_done():
                    break
        else:
            last_print = 0.0
            while True:
                run_one_shard()
                attempt_sentences()
                now = time.monotonic()
                if now - last_print >= 1.0:
                    sys.stderr.write("\033[2J\033[H" if sys.stderr.isatty() else "\n")
                    sys.stderr.write(dashboard.render_plain() + "\n")
                    sys.stderr.flush()
                    last_print = now
                if bench_done():
                    break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        saver.close()
        partial = chapters.current_size() > 0
        chapters.close()
        if partial:
            gs.chapters_written = chapters.chapter_count
        from .runtime import print_final_report
        print_final_report(cfg, gs, chapters.chapter_count, interrupted)
