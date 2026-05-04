"""Live terminal dashboard with rich panels and a plain-text fallback."""

from __future__ import annotations

import sys
import time
from pathlib import Path

try:
    from rich.align import Align
    from rich.box import ROUNDED, SIMPLE_HEAVY
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    HAVE_RICH = True
except ImportError:  # pragma: no cover -- rich is optional
    HAVE_RICH = False

from collections import deque

from .config import Config
from .output import ChapterAccumulator
from .stats import GlobalStats, RateMeter, WorkerStats
from .word_pool import WordPool


def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_rate(r: float) -> str:
    if r >= 1_000_000:
        return f"{r / 1_000_000:.2f}M/s"
    if r >= 1_000:
        return f"{r / 1_000:.1f}k/s"
    return f"{r:.1f}/s"


def fmt_runtime(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def process_rss_mb() -> float | None:
    """Best-effort RSS memory in MB. Returns None when unavailable."""
    try:
        import psutil  # type: ignore
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    try:
        import resource  # type: ignore
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB, macOS reports bytes.
        if sys.platform == "darwin":
            return rss / (1024 * 1024)
        return rss / 1024
    except Exception:
        return None


class Dashboard:
    def __init__(self, cfg: Config, gs: GlobalStats,
                 worker_stats: dict[int, WorkerStats],
                 pool: WordPool, rates: dict[str, RateMeter],
                 recent_sentences: deque[tuple[str, int, int, str]],
                 chapters: ChapterAccumulator) -> None:
        self.cfg = cfg
        self.gs = gs
        self.workers = worker_stats
        self.pool = pool
        self.rates = rates
        self.recent_sents = recent_sentences
        self.chapters = chapters
        self.use_rich = HAVE_RICH and not cfg.no_rich and not cfg.quiet
        self.console = Console() if self.use_rich else None

    # -- rich rendering --

    def _header(self):
        title = Text("MONKEYS ON TYPEWRITERS", style="bold magenta")
        sub = Text(
            f"  status: running   workers: {len(self.workers)}   "
            f"runtime: {fmt_runtime(self.gs.runtime)}",
            style="dim",
        )
        body = Group(Align.center(title), Align.center(sub))
        return Panel(body, border_style="magenta", box=ROUNDED)

    def _stats_panel(self):
        t = Table.grid(padding=(0, 2))
        t.add_column(style="cyan", justify="right")
        t.add_column(style="white")

        t.add_row("characters", fmt_int(self.gs.total_chars))
        t.add_row("batches", fmt_int(self.gs.total_batches))
        t.add_row("candidate tokens", fmt_int(self.gs.total_tokens))
        t.add_row("valid words", fmt_int(self.gs.total_valid))
        t.add_row("unique words", fmt_int(self.pool.unique))
        t.add_row("longest word", self.pool.longest or "-")
        t.add_row("", "")
        t.add_row("candidate sentences", fmt_int(self.gs.candidate_sentences))
        t.add_row("readability passes", fmt_int(self.gs.readability_passes))
        t.add_row("plausible (grammar)", fmt_int(self.gs.plausible_sentences))
        t.add_row("strong (grammar)", fmt_int(self.gs.strong_sentences))
        t.add_row("saved", f"[bold green]{fmt_int(self.gs.saved_sentences)}[/]")
        t.add_row("duplicates", fmt_int(self.gs.duplicate_sentences))
        t.add_row("chapters written",
                  f"[bold magenta]{fmt_int(self.gs.chapters_written)}[/]")
        return Panel(t, title="counters", border_style="cyan", box=ROUNDED)

    def _rates_panel(self):
        t = Table.grid(padding=(0, 2))
        t.add_column(style="yellow", justify="right")
        t.add_column(style="white")
        t.add_row("chars/sec", fmt_rate(self.rates["chars"].rate()))
        t.add_row("tokens/sec", fmt_rate(self.rates["tokens"].rate()))
        t.add_row("valid words/sec", fmt_rate(self.rates["valid"].rate()))
        t.add_row("candidates/sec", fmt_rate(self.rates["sent"].rate()))
        t.add_row("saved/sec", fmt_rate(self.rates["saved"].rate()))
        return Panel(t, title="rates (5s window)",
                     border_style="yellow", box=ROUNDED)

    def _best_panel(self):
        if self.gs.best_read_sentence:
            best = Text(self.gs.best_read_sentence, style="bold green")
            sub = Text(
                f"grammar {self.gs.best_read_grammar}   "
                f"readability {self.gs.best_read_score}   "
                f"{self.gs.best_read_classification}",
                style="dim",
            )
        elif self.gs.best_sentence:
            best = Text(self.gs.best_sentence, style="yellow")
            sub = Text(
                f"grammar {self.gs.best_score}   {self.gs.best_classification}   "
                f"(not yet readable)",
                style="dim",
            )
        else:
            best = Text("(no candidate yet)", style="dim italic")
            sub = Text("")
        body = Group(best, sub)
        return Panel(body, title="best sentence so far",
                     border_style="green", box=ROUNDED)

    def _chapter_panel(self):
        cur = self.chapters.current_size()
        target = self.chapters.target
        title_preview = self.chapters.current_title_preview()
        bar_width = 24
        filled = int(bar_width * cur / max(1, target))
        bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
        lines = [
            Text(f"chapters written: {self.gs.chapters_written}",
                 style="bold magenta"),
            Text(f"in progress: {title_preview}", style="white"),
            Text(f"  {bar}  {cur}/{target} sentences", style="dim"),
        ]
        if self.chapters.buf.sentences:
            tail = self.chapters.buf.sentences[-1]
            preview = tail if len(tail) <= 60 else tail[:57] + "..."
            lines.append(Text(f"  ...{preview}", style="italic dim"))
        return Panel(Group(*lines), title="current chapter",
                     border_style="magenta", box=ROUNDED)

    def _recent_words_panel(self):
        recent = list(self.pool.recent)[-30:]
        text = " ".join(recent) if recent else "(none yet)"
        return Panel(Text(text, style="white"),
                     title=f"recent words (last {len(recent)})",
                     border_style="blue", box=ROUNDED)

    def _recent_sentences_panel(self):
        if not self.recent_sents:
            body = Text("(none saved yet)", style="dim italic")
        else:
            t = Table.grid(padding=(0, 1))
            t.add_column(style="dim", width=4, justify="right")
            t.add_column(style="dim", width=4, justify="right")
            t.add_column(style="white")
            for sent, grammar, read, _klass in list(self.recent_sents)[-8:]:
                combined = (grammar + read) // 2
                color = ("green" if combined >= 85
                        else "yellow" if combined >= 70
                        else "white")
                t.add_row(f"g{grammar}", f"r{read}",
                          f"[{color}]{sent}[/]")
            body = t
        return Panel(body,
                     title="recent saved sentences (g=grammar r=readability)",
                     border_style="green", box=ROUNDED)

    def _workers_panel(self):
        t = Table(box=SIMPLE_HEAVY, expand=True, pad_edge=False)
        t.add_column("id", style="cyan", justify="right", width=4)
        t.add_column("batches", justify="right")
        t.add_column("chars", justify="right")
        t.add_column("chars/s", justify="right")
        t.add_column("valid", justify="right")
        t.add_column("age", justify="right")
        t.add_column("status", justify="center")
        now = time.monotonic()
        for wid in sorted(self.workers):
            ws = self.workers[wid]
            age = now - ws.last_update if ws.last_update else 0.0
            status = "[green]active[/]" if age < 5.0 else "[red]stalled[/]"
            t.add_row(
                str(ws.wid),
                fmt_int(ws.batches),
                fmt_int(ws.chars),
                fmt_rate(ws.chars_per_sec),
                fmt_int(ws.valid),
                f"{age:.1f}s",
                status,
            )
        return Panel(t, title="workers", border_style="magenta", box=ROUNDED)

    def _footer(self):
        t = Text()
        t.append("sentences: ", style="dim")
        t.append(Path(self.cfg.output).name, style="white")
        t.append(" + ", style="dim")
        t.append(Path(self.cfg.jsonl).name, style="white")
        t.append("    chapters: ", style="dim")
        t.append(Path(self.cfg.chapter_output).name, style="white")
        t.append(" + ", style="dim")
        t.append(Path(self.cfg.chapter_jsonl).name, style="white")
        t.append("    Ctrl+C to stop", style="dim italic")
        return Panel(t, border_style="dim", box=ROUNDED)

    def render_layout(self):
        layout = Layout()
        worker_rows = min(max(len(self.workers), 1), 12) + 4
        layout.split_column(
            Layout(self._header(), name="header", size=3),
            Layout(name="body"),
            Layout(self._workers_panel(), name="workers", size=worker_rows),
            Layout(self._footer(), name="footer", size=3),
        )
        layout["body"].split_row(
            Layout(name="left", ratio=2),
            Layout(name="right", ratio=3),
        )
        layout["left"].split_column(
            Layout(self._stats_panel(), name="stats"),
            Layout(self._rates_panel(), name="rates", size=9),
        )
        layout["right"].split_column(
            Layout(self._best_panel(), name="best", size=6),
            Layout(self._chapter_panel(), name="chapter", size=8),
            Layout(self._recent_words_panel(), name="recent_words", size=6),
            Layout(self._recent_sentences_panel(), name="recent_sents"),
        )
        return layout

    # -- plain text fallback --

    def render_plain(self) -> str:
        lines: list[str] = []
        lines.append(f"== Monkeys on Typewriters == "
                     f"runtime {fmt_runtime(self.gs.runtime)} "
                     f"workers {len(self.workers)}")
        lines.append(
            f"chars {fmt_int(self.gs.total_chars)}  "
            f"chars/s {fmt_rate(self.rates['chars'].rate())}  "
            f"valid {fmt_int(self.gs.total_valid)}  "
            f"unique {fmt_int(self.pool.unique)}  "
            f"longest {self.pool.longest or '-'}"
        )
        lines.append(
            f"candidates {fmt_int(self.gs.candidate_sentences)}  "
            f"readable {fmt_int(self.gs.readability_passes)}  "
            f"saved {fmt_int(self.gs.saved_sentences)}  "
            f"chapters {fmt_int(self.gs.chapters_written)}"
        )
        lines.append(
            f"chapter in progress: {self.chapters.current_title_preview()}  "
            f"({self.chapters.current_size()}/{self.chapters.target})"
        )
        if self.gs.best_read_sentence:
            lines.append(
                f"best (saved) g{self.gs.best_read_grammar} "
                f"r{self.gs.best_read_score}: {self.gs.best_read_sentence}"
            )
        elif self.gs.best_sentence:
            lines.append(
                f"best (candidate) g{self.gs.best_score} "
                f"({self.gs.best_classification}): {self.gs.best_sentence}"
            )
        recent_words = " ".join(list(self.pool.recent)[-15:])
        if recent_words:
            lines.append(f"recent words: {recent_words}")
        for sent, grammar, read, _klass in list(self.recent_sents)[-3:]:
            lines.append(f"  saved g{grammar} r{read}: {sent}")
        return "\n".join(lines)
