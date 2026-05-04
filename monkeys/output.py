"""Output writers: bounded LRU dedupe, sentence saver, chapter accumulator."""

from __future__ import annotations

import collections
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .pos import POSGuesser
from .scoring import GrammarScorer, ReadabilityScorer, SentenceCandidate
from .stats import GlobalStats


class DedupCache:
    """Bounded LRU dedupe set. add() returns False on duplicate."""

    def __init__(self, maxn: int = 10_000) -> None:
        self.maxn = maxn
        self.set: set[str] = set()
        self.deque: collections.deque[str] = collections.deque()

    def add(self, key: str) -> bool:
        if key in self.set:
            return False
        self.set.add(key)
        self.deque.append(key)
        while len(self.deque) > self.maxn:
            old = self.deque.popleft()
            self.set.discard(old)
        return True


class ResultSaver:
    """Writes saved sentences to txt + jsonl. Fresh by default; --append
    keeps existing content. The dedupe cache prevents re-saving identical
    sentences within a run."""

    def __init__(self, txt_path: str, jsonl_path: str,
                 append: bool = False) -> None:
        self.txt_path = Path(txt_path)
        self.jsonl_path = Path(jsonl_path)
        mode = "a" if append else "w"
        self.txt = self.txt_path.open(mode, encoding="utf-8", buffering=1)
        self.jsonl = self.jsonl_path.open(mode, encoding="utf-8", buffering=1)
        self.dedup = DedupCache(10_000)

    def save(self, cand: SentenceCandidate, gs: GlobalStats,
             workers: int) -> bool:
        rendered = cand.rendered or GrammarScorer.render(cand.words)
        key = rendered.lower()
        if not self.dedup.add(key):
            return False
        ts = time.time()
        self.txt.write(
            f"[g{cand.score:>3} r{cand.read_score:>3} "
            f"c{cand.coherence_score:>3} n{cand.novelty_score:>3} "
            f"i{cand.interest_score:>3}] {rendered}\n"
        )
        record = {
            "timestamp": ts,
            "sentence": rendered,
            "grammar_score": cand.score,
            "readability_score": cand.read_score,
            "coherence_score": cand.coherence_score,
            "novelty_score": cand.novelty_score,
            "interest_score": cand.interest_score,
            "readability_label": ReadabilityScorer.label(cand.read_score),
            "classification": cand.classification,
            "template": cand.template_name,
            "words": cand.words,
            "pos": cand.pos,
            "total_chars": gs.total_chars,
            "total_valid_words": gs.total_valid,
            "workers": workers,
            "runtime_seconds": round(gs.runtime, 3),
        }
        self.jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True

    def close(self) -> None:
        try:
            self.txt.close()
        except Exception:
            pass
        try:
            self.jsonl.close()
        except Exception:
            pass


@dataclass
class _ChapterBuf:
    sentences: list[str] = field(default_factory=list)
    grammar_scores: list[int] = field(default_factory=list)
    read_scores: list[int] = field(default_factory=list)
    classifications: list[str] = field(default_factory=list)
    word_counts: collections.Counter = field(default_factory=collections.Counter)
    pos_word_counts: dict[str, collections.Counter] = field(
        default_factory=lambda: collections.defaultdict(collections.Counter))
    started_ts: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)


class ChapterAccumulator:
    """Buckets saved sentences into titled chapters.

    Title is the most-frequent NOUN/ADJ/VERB in the chapter (length >= 3),
    falling back to the most-frequent any-content word. Output: Markdown
    (chapters.md) with H2 chapter headings and prose paragraphs of ~4
    sentences each, plus a structured chapters.jsonl line per chapter.
    """

    def __init__(self, target_size: int, md_path: str, jsonl_path: str,
                 pos: POSGuesser, append: bool = False) -> None:
        self.target = max(1, target_size)
        self.pos = pos
        self.md_path = Path(md_path)
        self.jsonl_path = Path(jsonl_path)
        mode = "a" if append else "w"
        self.md = self.md_path.open(mode, encoding="utf-8", buffering=1)
        self.jsonl = self.jsonl_path.open(mode, encoding="utf-8", buffering=1)
        self.chapter_count = 0
        self.buf = _ChapterBuf()
        self._titles_used: set[str] = set()
        try:
            if self.md_path.stat().st_size == 0:
                self.md.write("# Monkeys on Typewriters -- Collected Works\n\n")
        except OSError:
            pass

    def add(self, rendered: str, grammar: int, read_score: int,
            classification: str, words: list[str]) -> bool:
        b = self.buf
        b.sentences.append(rendered)
        b.grammar_scores.append(grammar)
        b.read_scores.append(read_score)
        b.classifications.append(classification)
        for w in words:
            b.word_counts[w] += 1
            tag = self.pos.guess(w)
            b.pos_word_counts[tag][w] += 1
        if len(b.sentences) >= self.target:
            self.close_chapter()
            return True
        return False

    def _pick_title(self) -> str:
        b = self.buf
        for tag in ("NOUN", "ADJ", "VERB"):
            counts = b.pos_word_counts.get(tag, collections.Counter())
            cands = [(w, c) for w, c in counts.items()
                     if len(w) >= 3 and w not in self._titles_used]
            if cands:
                cands.sort(key=lambda x: (-x[1], -len(x[0]), x[0]))
                topic = cands[0][0]
                self._titles_used.add(topic)
                return f"The {topic.capitalize()}"
        cands = [(w, c) for w, c in b.word_counts.items() if len(w) >= 3]
        if not cands:
            cands = list(b.word_counts.items())
        if cands:
            cands.sort(key=lambda x: (-x[1], -len(x[0]), x[0]))
            topic = cands[0][0]
            self._titles_used.add(topic)
            return f"The {topic.capitalize()}"
        return "Untitled"

    def close_chapter(self) -> None:
        b = self.buf
        if not b.sentences:
            return
        self.chapter_count += 1
        title = self._pick_title()
        closed_ts = time.time()
        avg_g = sum(b.grammar_scores) / len(b.grammar_scores)
        avg_r = sum(b.read_scores) / len(b.read_scores)

        self.md.write(f"\n## Chapter {self.chapter_count}: {title}\n\n")
        self.md.write(
            f"*{len(b.sentences)} sentences -- "
            f"avg grammar {avg_g:.0f}, avg readability {avg_r:.0f}*\n\n"
        )
        for i in range(0, len(b.sentences), 4):
            para = " ".join(b.sentences[i:i + 4])
            self.md.write(para + "\n\n")

        record = {
            "chapter": self.chapter_count,
            "title": title,
            "sentence_count": len(b.sentences),
            "avg_grammar_score": round(avg_g, 2),
            "avg_readability_score": round(avg_r, 2),
            "sentences": b.sentences,
            "grammar_scores": b.grammar_scores,
            "readability_scores": b.read_scores,
            "classifications": b.classifications,
            "started_ts": b.started_ts,
            "closed_ts": closed_ts,
            "duration_seconds": round(time.monotonic() - b.started_mono, 3),
        }
        self.jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.buf = _ChapterBuf()

    def current_title_preview(self) -> str:
        b = self.buf
        if not b.sentences:
            return "(empty)"
        for tag in ("NOUN", "ADJ", "VERB"):
            counts = b.pos_word_counts.get(tag, collections.Counter())
            cands = [(w, c) for w, c in counts.items() if len(w) >= 3]
            if cands:
                cands.sort(key=lambda x: (-x[1], -len(x[0]), x[0]))
                return f"The {cands[0][0].capitalize()}"
        return "Untitled"

    def current_size(self) -> int:
        return len(self.buf.sentences)

    def close(self) -> None:
        if self.buf.sentences:
            self.close_chapter()
        try:
            self.md.close()
        except Exception:
            pass
        try:
            self.jsonl.close()
        except Exception:
            pass
