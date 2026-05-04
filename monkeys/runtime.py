"""Main process orchestrator: spawns workers, drives the dashboard,
attempts sentence builds each tick, and writes the final report."""

from __future__ import annotations

import collections
import datetime as _dt
import multiprocessing as mp
import queue as queue_mod
import random
import signal
import sys
import time
from pathlib import Path

from .config import Config
from .dashboard import (
    Dashboard,
    fmt_int,
    fmt_rate,
    fmt_runtime,
    process_rss_mb,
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
from .sentence_builder import SentenceBuilder
from .stats import GlobalStats, RateMeter, WorkerStats
from .word_pool import WordPool
from .workers import worker_proc

try:
    from rich.live import Live  # type: ignore
except ImportError:  # pragma: no cover -- rich is optional
    Live = None  # type: ignore


def run(cfg: Config) -> None:
    if cfg.workers <= 0:
        cfg.workers = max(1, mp.cpu_count())

    # Native engine has its own runtime path: single-process, Rayon
    # threads inside Rust. Fall through to the multiprocessing path
    # if effective_engine resolved to bytes/choices (no native module).
    if cfg.effective_engine == "native":
        from .native_runner import run_native
        run_native(cfg)
        return

    # Optional timestamped run directory: rebases all output paths.
    if cfg.run_dir:
        ts = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        base = Path(cfg.run_dir) / f"run-{ts}"
        base.mkdir(parents=True, exist_ok=True)
        cfg.output = str(base / Path(cfg.output).name)
        cfg.jsonl = str(base / Path(cfg.jsonl).name)
        cfg.chapter_output = str(base / Path(cfg.chapter_output).name)
        cfg.chapter_jsonl = str(base / Path(cfg.chapter_jsonl).name)

    if cfg.dictionary_profile == "fallback" and not cfg.dictionary:
        # Default path: legacy DictionaryLoader (system + embedded).
        word_set, dict_source = DictionaryLoader.load(
            cfg.dictionary, cfg.min_token_length, cfg.max_token_length,
        )
        lex = None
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
    eff_engine = cfg.effective_engine
    if not cfg.quiet:
        print(f"[monkeys] dictionary: {dict_source} ({len(word_set):,} words)",
              file=sys.stderr)
        engine_note = (
            eff_engine if eff_engine == cfg.engine
            else f"{eff_engine} (fallback from {cfg.engine!r})"
        )
        print(
            f"[monkeys] workers: {cfg.workers}   batch_size: {cfg.batch_size:,}"
            f"   space_prob: {cfg.space_prob}   engine: {engine_note}"
            f"   boundary: {cfg.boundary_mode}"
            f"   lexicon: {cfg.lexicon_mode}",
            file=sys.stderr,
        )

    # Shared coordination primitives.
    ctx = mp.get_context("spawn") if sys.platform == "win32" else mp.get_context()
    stop_event = ctx.Event()
    result_q = ctx.Queue(maxsize=10_000)

    workers: list[mp.Process] = []
    for wid in range(cfg.workers):
        proc = ctx.Process(
            target=worker_proc,
            args=(wid, cfg, word_set, result_q, stop_event),
            daemon=True,
            name=f"monkey-{wid}",
        )
        proc.start()
        workers.append(proc)

    gs = GlobalStats()
    worker_stats: dict[int, WorkerStats] = {
        wid: WorkerStats(wid=wid) for wid in range(cfg.workers)
    }
    pos = POSGuesser()
    pool = WordPool(
        cfg.max_word_pool, pos,
        long_word_bias=cfg.long_word_bias,
        preferred_word_len=cfg.preferred_content_word_len,
    )
    # Lexicon-mode pre-seeding. The pool just needs the vocabulary
    # registered (so the per-POS samplers can find words); worker
    # discoveries drive real frequencies. For curated mode we bump the
    # initial counts so the lexicon outweighs random hits.
    if lex is not None and cfg.lexicon_mode in ("assisted", "curated"):
        seed_count = 4 if cfg.lexicon_mode == "curated" else 1
        if seed_count == 1:
            pool.add_many(list(lex.words), source="seeded")
        else:
            pool.add_many(list(lex.words) * seed_count, source="seeded")
    if cfg.seed is not None:
        from .seeding import derive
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
    recent_sents: collections.deque[tuple[str, int, int, str]] = collections.deque(maxlen=20)
    dashboard = Dashboard(cfg, gs, worker_stats, pool, rates, recent_sents,
                          chapters)

    tick_period = 1.0 / max(0.5, cfg.refresh_rate)

    def drain_queue(deadline: float) -> None:
        """Drain incoming worker messages until deadline."""
        while time.monotonic() < deadline:
            try:
                msg = result_q.get(timeout=0.01)
            except queue_mod.Empty:
                return
            wid = msg["wid"]
            ws = worker_stats.get(wid)
            if ws is None:
                ws = WorkerStats(wid=wid)
                worker_stats[wid] = ws
            ws.batches += msg["batches"]
            ws.chars += msg["chars"]
            ws.tokens += msg["tokens"]
            valids = msg["valid"]
            ws.valid += len(valids)
            ws.last_update = msg["ts"]

            # Per-worker chars/sec smoothed over ~1s.
            now = ws.last_update
            if ws.last_total_chars_time == 0.0:
                ws.last_total_chars = ws.chars
                ws.last_total_chars_time = now
            else:
                dt = now - ws.last_total_chars_time
                if dt >= 0.5:
                    ws.chars_per_sec = (ws.chars - ws.last_total_chars) / dt
                    ws.last_total_chars = ws.chars
                    ws.last_total_chars_time = now

            gs.total_batches += msg["batches"]
            gs.total_chars += msg["chars"]
            gs.total_tokens += msg["tokens"]
            gs.total_valid += len(valids)

            # Backpressure attribution: only valid-word strings can be lost.
            gs.valid_lost += msg.get("valid_lost", 0)
            gs.queue_misses += msg.get("queue_misses", 0)

            rates["chars"].add(msg["chars"])
            rates["tokens"].add(msg["tokens"])
            rates["valid"].add(len(valids))

            if valids:
                pool.add_many(valids)
                # Stream-mode buffer: arrival-order discovered words.
                builder.append_stream(valids)

            longest = msg["longest"]
            if longest and len(longest) > len(gs.longest_word):
                gs.longest_word = longest

    def _build_one():
        """Pick a build strategy according to cfg.sentence_mode."""
        mode = cfg.sentence_mode
        if mode == "stream":
            return builder.build_stream()
        if mode == "hybrid":
            # 70% pool, 30% stream -- pool gives the bulk of clean
            # output, stream injects unfiltered serendipity.
            if builder.rng.random() < 0.30:
                cand = builder.build_stream()
                if cand is not None:
                    return cand
        return builder.build()

    def attempt_sentences() -> None:
        for _ in range(cfg.sentence_attempts_per_tick):
            cand = _build_one()
            if cand is None:
                return
            cand.score = GrammarScorer.score(cand)
            cand.read_score = ReadabilityScorer.score(cand)
            cand.coherence_score = CoherenceScorer.score(cand)
            cand.novelty_score = NoveltyScorer.score(cand, pool.counts)
            cand.semantic_score = SemanticScorer.score(cand)
            cand.imageability_score = ImageabilityScorer.score(cand)
            annotate_source_purity(cand, pool.discovered, cfg.lexicon_mode)
            metrics = compute_lexical_metrics(
                cand, lex.syllables if lex is not None else None,
            )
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

            # FOG gates: skip if outside the configured complexity band.
            fog_ok = cfg.min_fog <= cand.fog_score <= cfg.max_fog
            if (fog_ok and cand.score >= cfg.save_threshold
                    and cand.read_score >= cfg.readability_threshold):
                if saver.save(cand, gs, cfg.workers):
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

    # On Windows, Ctrl+Break delivers SIGBREAK (not KeyboardInterrupt by default).
    if hasattr(signal, "SIGBREAK"):
        def _sigbreak_handler(signum, frame):
            raise KeyboardInterrupt()
        try:
            signal.signal(signal.SIGBREAK, _sigbreak_handler)
        except (ValueError, OSError):
            pass

    def main_loop_once() -> None:
        deadline = time.monotonic() + tick_period
        drain_queue(deadline)
        attempt_sentences()

    # Reset the runtime clock now that startup work (lexicon load,
    # worker spawn pickling, pool pre-seeding) is finished. Previously
    # gs.start_time was set at GlobalStats() construction, which made
    # short benches charge throughput for time spent on init.
    gs.start_time = time.monotonic()

    bench_deadline: float | None = (
        gs.start_time + cfg.benchmark_seconds if cfg.benchmark else None
    )

    def bench_done() -> bool:
        return bench_deadline is not None and time.monotonic() >= bench_deadline

    try:
        if dashboard.use_rich and Live is not None:
            with Live(dashboard.render_layout(),
                      console=dashboard.console,
                      refresh_per_second=cfg.refresh_rate,
                      screen=False,
                      transient=False) as live:
                while True:
                    main_loop_once()
                    live.update(dashboard.render_layout())
                    if bench_done():
                        break
        elif cfg.quiet:
            while True:
                main_loop_once()
                if bench_done():
                    break
        else:
            last_print = 0.0
            while True:
                main_loop_once()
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
        stop_event.set()
        end_drain = time.monotonic() + 1.5
        drain_queue(end_drain)
        for w in workers:
            w.join(timeout=2.0)
        for w in workers:
            if w.is_alive():
                try:
                    w.terminate()
                except Exception:
                    pass
        saver.close()
        partial = chapters.current_size() > 0
        chapters.close()
        if partial:
            gs.chapters_written = chapters.chapter_count
        print_final_report(cfg, gs, chapters.chapter_count, interrupted)


def print_final_report(cfg: Config, gs: GlobalStats, chapter_count: int,
                       interrupted: bool) -> None:
    lines: list[str] = []
    lines.append("")
    lines.append("=" * 64)
    if cfg.benchmark:
        lines.append("  MONKEYS ON TYPEWRITERS -- BENCHMARK REPORT")
    else:
        lines.append("  MONKEYS ON TYPEWRITERS -- FINAL REPORT")
    if interrupted:
        lines.append("  (stopped by Ctrl+C)")
    lines.append("=" * 64)
    runtime = max(gs.runtime, 1e-6)
    avg_cps = gs.total_chars / runtime
    lines.append(f"  runtime              : {fmt_runtime(runtime)}")
    lines.append(f"  workers used         : {cfg.workers}")
    lines.append(f"  engine               : {cfg.effective_engine}")
    lines.append(f"  boundary mode        : {cfg.boundary_mode}")
    lines.append(f"  total chars          : {fmt_int(gs.total_chars)}")
    lines.append(f"  avg chars/sec        : {fmt_rate(avg_cps)}")
    lines.append(f"  total batches        : {fmt_int(gs.total_batches)}")
    lines.append(f"  candidate tokens     : {fmt_int(gs.total_tokens)}")
    lines.append(f"  total valid words    : {fmt_int(gs.total_valid)}")
    lines.append(f"  longest word         : {gs.longest_word or '-'}")
    lines.append(f"  candidate sents      : {fmt_int(gs.candidate_sentences)}")
    lines.append(f"  readability passes   : {fmt_int(gs.readability_passes)}")
    lines.append(f"  plausible (grammar)  : {fmt_int(gs.plausible_sentences)}")
    lines.append(f"  strong (grammar)     : {fmt_int(gs.strong_sentences)}")
    lines.append(f"  saved sentences      : {fmt_int(gs.saved_sentences)}")
    lines.append(f"  duplicates skipped   : {fmt_int(gs.duplicate_sentences)}")
    lines.append(f"  chapters written     : {fmt_int(chapter_count)}")
    lines.append(f"  best grammar score   : {gs.best_score}")
    lines.append(f"  best by grammar      : {gs.best_sentence or '-'}")
    lines.append(
        f"  best (saved) g/r     : "
        f"{gs.best_read_grammar}/{gs.best_read_score}"
    )
    lines.append(f"  best (saved) sentence: {gs.best_read_sentence or '-'}")
    if gs.queue_misses or gs.valid_lost:
        lines.append(
            f"  queue misses         : {fmt_int(gs.queue_misses)}  "
            f"(valid words lost: {fmt_int(gs.valid_lost)})"
        )
    rss = process_rss_mb()
    if rss is not None:
        lines.append(f"  memory (RSS)         : {rss:.1f} MB")
    lines.append(f"  output (txt)         : {Path(cfg.output).resolve()}")
    lines.append(f"  output (jsonl)       : {Path(cfg.jsonl).resolve()}")
    lines.append(f"  chapters (md)        : {Path(cfg.chapter_output).resolve()}")
    lines.append(f"  chapters (jsonl)     : {Path(cfg.chapter_jsonl).resolve()}")
    lines.append("=" * 64)
    print("\n".join(lines))
