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
        # Phase 10F: txt prefix gains collocation, role, final.
        self.txt.write(
            f"[g{cand.score:>3} r{cand.read_score:>3} "
            f"c{cand.coherence_score:>3} sem{cand.semantic_score:>3} "
            f"role{cand.semantic_role_score:>3} "
            f"col{cand.collocation_score:>3} "
            f"img{cand.imageability_score:>3} "
            f"i{cand.interest_score:>3} "
            f"f{cand.final_score:>3} "
            f"src:{int(cand.discovered_ratio*100):>3}% "
            f"fog{cand.fog_score:.1f}] "
            f"{rendered}\n"
        )
        record = {
            "timestamp": ts,
            "sentence": rendered,
            "grammar_score": cand.score,
            "readability_score": cand.read_score,
            "coherence_score": cand.coherence_score,
            "novelty_score": cand.novelty_score,
            "semantic_score": cand.semantic_score,
            "imageability_score": cand.imageability_score,
            "interest_score": cand.interest_score,
            "collocation_score": cand.collocation_score,
            "semantic_role_score": cand.semantic_role_score,
            "final_score": cand.final_score,
            "fog_score": cand.fog_score,
            "avg_word_len": cand.avg_word_len,
            "avg_content_word_len": cand.avg_content_word_len,
            "long_word_count": cand.long_word_count,
            "complex_word_count": cand.complex_word_count,
            "source_mode": cand.source_mode,
            "discovered_word_count": cand.discovered_word_count,
            "seeded_word_count": cand.seeded_word_count,
            "discovered_content_word_count": cand.discovered_content_word_count,
            "seeded_content_word_count": cand.seeded_content_word_count,
            "discovered_ratio": cand.discovered_ratio,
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

    Three modes:

    - ``bucket`` (default): close at ``target_size``. Title is the
      most-frequent NOUN/ADJ/VERB in the chapter (length >= 3).
    - ``theme``: the first sentence sets a theme word (its highest-
      frequency NOUN of length >= 3). Subsequent sentences are only
      admitted into the chapter if they contain the theme word; the
      others are dropped on the floor (still in the txt/jsonl streams).
      Closes when ``target_size`` admitted sentences accumulate.
    - ``anthology``: never closes per-target. The accumulator keeps a
      running top-K list ranked by interest score and emits one big
      "anthology" chapter at shutdown.
    """

    def __init__(self, target_size: int, md_path: str, jsonl_path: str,
                 pos: POSGuesser, append: bool = False,
                 mode: str = "bucket") -> None:
        self.target = max(1, target_size)
        self.pos = pos
        self.mode = mode
        self.md_path = Path(md_path)
        self.jsonl_path = Path(jsonl_path)
        fmode = "a" if append else "w"
        self.md = self.md_path.open(fmode, encoding="utf-8", buffering=1)
        self.jsonl = self.jsonl_path.open(fmode, encoding="utf-8", buffering=1)
        self.chapter_count = 0
        self.buf = _ChapterBuf()
        self._titles_used: set[str] = set()
        # Theme mode bookkeeping.
        self._theme_word: str | None = None
        # Anthology mode bookkeeping: list of (interest, rendered, ...).
        self._anthology: list[tuple[int, str, int, int, str, list[str]]] = []
        self._anthology_cap = max(self.target * 20, 50)
        try:
            if self.md_path.stat().st_size == 0:
                if mode == "anthology":
                    title = "# Monkeys on Typewriters -- Anthology\n\n"
                else:
                    title = "# Monkeys on Typewriters -- Collected Works\n\n"
                self.md.write(title)
        except OSError:
            pass

    def add(self, rendered: str, grammar: int, read_score: int,
            classification: str, words: list[str],
            interest: int = 0) -> bool:
        if self.mode == "anthology":
            self._anthology.append(
                (interest, rendered, grammar, read_score,
                 classification, list(words))
            )
            # Cap to prevent unbounded growth; trim by keeping top-K.
            if len(self._anthology) > self._anthology_cap * 2:
                self._anthology.sort(key=lambda x: x[0], reverse=True)
                self._anthology = self._anthology[: self._anthology_cap]
            return False

        if self.mode == "theme":
            # Establish theme on first sentence of a fresh chapter.
            if self._theme_word is None:
                self._theme_word = self._pick_theme_from(words)
            elif self._theme_word not in (w.lower() for w in words):
                # Sentence doesn't fit the theme; reject.
                return False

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

    def _pick_theme_from(self, words: list[str]) -> str | None:
        """Pick a theme word from a sentence: longest content word."""
        candidates = [w.lower() for w in words if len(w) >= 3]
        if not candidates:
            return None
        # Prefer NOUN if any.
        nouns = [w for w in candidates if self.pos.guess(w) == "NOUN"]
        pool = nouns or candidates
        # Stable choice: longest, alphabetic tiebreak.
        pool.sort(key=lambda w: (-len(w), w))
        return pool[0]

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
        if self.mode == "theme" and self._theme_word:
            title = f"The {self._theme_word.capitalize()}"
        else:
            title = self._pick_title()
        closed_ts = time.time()
        avg_g = sum(b.grammar_scores) / len(b.grammar_scores)
        avg_r = sum(b.read_scores) / len(b.read_scores)

        self.md.write(f"\n## Chapter {self.chapter_count}: {title}\n\n")
        self.md.write(
            f"*{len(b.sentences)} sentences -- "
            f"avg grammar {avg_g:.0f}, avg readability {avg_r:.0f}"
        )
        if self.mode == "theme" and self._theme_word:
            self.md.write(f" -- theme: {self._theme_word}")
        self.md.write("*\n\n")
        for i in range(0, len(b.sentences), 4):
            para = " ".join(b.sentences[i:i + 4])
            self.md.write(para + "\n\n")

        record = {
            "chapter": self.chapter_count,
            "title": title,
            "mode": self.mode,
            "theme": self._theme_word,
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
        self._theme_word = None  # next chapter picks a fresh theme

    def current_title_preview(self) -> str:
        if self.mode == "anthology":
            return f"Anthology ({len(self._anthology)} collected)"
        if self.mode == "theme" and self._theme_word:
            return f"The {self._theme_word.capitalize()}"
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
        if self.mode == "anthology":
            return len(self._anthology)
        return len(self.buf.sentences)

    def close(self) -> None:
        if self.mode == "anthology":
            self._flush_anthology()
        elif self.buf.sentences:
            self.close_chapter()
        try:
            self.md.close()
        except Exception:
            pass
        try:
            self.jsonl.close()
        except Exception:
            pass

    def _flush_anthology(self) -> None:
        """Emit the top-K sentences ranked by interest as one anthology."""
        if not self._anthology:
            return
        self._anthology.sort(key=lambda x: x[0], reverse=True)
        top = self._anthology[: self._anthology_cap]
        self.chapter_count += 1
        avg_int = sum(t[0] for t in top) / len(top)

        self.md.write(f"\n## Anthology: top {len(top)} by interest\n\n")
        self.md.write(f"*avg interest score {avg_int:.0f}*\n\n")
        for i, (interest, rendered, _g, _r, _k, _w) in enumerate(top, 1):
            self.md.write(f"{i}. *(i{interest})* {rendered}\n")
        self.md.write("\n")

        record = {
            "chapter": self.chapter_count,
            "mode": "anthology",
            "title": f"top {len(top)} by interest",
            "sentence_count": len(top),
            "avg_interest_score": round(avg_int, 2),
            "sentences": [t[1] for t in top],
            "interest_scores": [t[0] for t in top],
            "grammar_scores": [t[2] for t in top],
            "readability_scores": [t[3] for t in top],
            "classifications": [t[4] for t in top],
        }
        self.jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
