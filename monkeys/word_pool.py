"""Word pool: frequency-tracked dictionary with cached per-POS samplers.

Sampling is hot (every sentence build hits sample_pos several times).
Rebuilding ``list(bucket.keys())`` and a weight vector each call is
expensive once the pool gets big. Each POS bucket is marked dirty on
mutation and lazily rebuilt the next time it is sampled. Rebuild cost
is amortised across many samples; the cumulative-weight array enables
a single ``random.choices`` call with no per-sample list construction.

Eviction: when the pool grows past ``max_size``, drop the least-frequent
~25% of words to keep memory bounded.
"""

from __future__ import annotations

import collections
import math
import random

from .pos import POSGuesser

_CONTENT_TAGS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})


class WordPool:
    def __init__(self, max_size: int, pos_guesser: POSGuesser,
                 long_word_bias: float = 0.0,
                 preferred_word_len: int = 4) -> None:
        self.max_size = max_size
        self.pos = pos_guesser
        self.counts: dict[str, int] = {}
        # Phase 8D: split counts by source so source-purity gates can
        # tell whether a word ever entered via random discovery vs was
        # pre-seeded from a lexicon. counts == discovered + seeded.
        self.discovered: dict[str, int] = {}
        self.seeded: dict[str, int] = {}
        self.by_pos: dict[str, dict[str, int]] = collections.defaultdict(dict)
        self.recent: collections.deque[str] = collections.deque(maxlen=60)
        self.unique = 0
        self.longest = ""
        self._pos_words: dict[str, list[str]] = {}
        self._pos_cum: dict[str, list[float]] = {}
        self._pos_dirty: set[str] = set()
        self._all_words: list[str] = []
        self._all_dirty: bool = True
        # Phase 7D: extra weight on longer content words at sample time.
        # Function-word buckets (ART/PRON/AUX/PREP/CONJ) ignore the bias.
        self._long_bias = max(0.0, float(long_word_bias))
        self._pref_len = max(1, int(preferred_word_len))

    def add_many(self, words: list[str], source: str = "discovered") -> int:
        """Add words, attributing them to ``source`` (``discovered`` or
        ``seeded``). Maintains both the totals (``counts``) and the
        per-source counts so source-purity gates can ask whether a
        candidate's words were ever produced by random discovery."""
        new_count = 0
        dirty = self._pos_dirty
        guess = self.pos.guess
        counts = self.counts
        by_pos = self.by_pos
        bucket = self.discovered if source == "discovered" else self.seeded
        for w in words:
            tag = guess(w)
            if w in counts:
                counts[w] += 1
                by_pos[tag][w] = counts[w]
            else:
                counts[w] = 1
                self.unique += 1
                by_pos[tag][w] = 1
                new_count += 1
                if len(w) > len(self.longest):
                    self.longest = w
                self._all_dirty = True
            bucket[w] = bucket.get(w, 0) + 1
            dirty.add(tag)
            self.recent.append(w)
        if len(counts) > self.max_size:
            self._evict()
        return new_count

    def add_counts(self, counts: dict[str, int],
                   source: str = "discovered") -> int:
        """Bulk-update counts from a {word: increment} mapping. Used by
        the native engine which returns aggregate per-shard counts.
        Returns the number of newly-introduced words."""
        new_count = 0
        dirty = self._pos_dirty
        guess = self.pos.guess
        own = self.counts
        by_pos = self.by_pos
        bucket = self.discovered if source == "discovered" else self.seeded
        for w, inc in counts.items():
            if inc <= 0:
                continue
            tag = guess(w)
            if w in own:
                own[w] += inc
                by_pos[tag][w] = own[w]
            else:
                own[w] = inc
                self.unique += 1
                by_pos[tag][w] = inc
                new_count += 1
                if len(w) > len(self.longest):
                    self.longest = w
                self._all_dirty = True
            bucket[w] = bucket.get(w, 0) + inc
            dirty.add(tag)
            # Recent: just sample one occurrence so the panel doesn't
            # repeat a single word ``inc`` times.
            self.recent.append(w)
        if len(own) > self.max_size:
            self._evict()
        return new_count

    def _evict(self) -> None:
        if not self.counts:
            return
        target = max(1, self.max_size - self.max_size // 4)
        items = sorted(self.counts.items(), key=lambda kv: kv[1])
        to_drop = len(items) - target
        if to_drop <= 0:
            return
        dirty_tags: set[str] = set()
        for w, _ in items[:to_drop]:
            self.counts.pop(w, None)
            tag = self.pos.guess(w)
            self.by_pos.get(tag, {}).pop(w, None)
            dirty_tags.add(tag)
        self._pos_dirty.update(dirty_tags)
        self._all_dirty = True
        self.unique = len(self.counts)

    def _rebuild_pos(self, tag: str) -> None:
        bucket = self.by_pos.get(tag)
        if not bucket:
            self._pos_words[tag] = []
            self._pos_cum[tag] = []
            self._pos_dirty.discard(tag)
            return
        words = list(bucket.keys())
        cum: list[float] = []
        running = 0.0
        # Long-word bias only applies to content tags; function words
        # (the/a/of/and/etc.) shouldn't get longer for the sake of it.
        is_content = tag in _CONTENT_TAGS and self._long_bias > 0.0
        for w in words:
            base = math.sqrt(bucket[w])
            if is_content:
                extra = max(0, len(w) - self._pref_len)
                base *= (1.0 + self._long_bias * extra)
            running += base
            cum.append(running)
        self._pos_words[tag] = words
        self._pos_cum[tag] = cum
        self._pos_dirty.discard(tag)

    def sample_pos(self, tag: str, rng: random.Random,
                   prefer_frequent: bool = True) -> str | None:
        bucket = self.by_pos.get(tag)
        if not bucket:
            return None
        if tag in self._pos_dirty or tag not in self._pos_words:
            self._rebuild_pos(tag)
        words = self._pos_words[tag]
        if not words:
            return None
        if not prefer_frequent or len(words) < 4:
            return rng.choice(words)
        return rng.choices(words, cum_weights=self._pos_cum[tag], k=1)[0]

    def random_word(self, rng: random.Random) -> str | None:
        if not self.counts:
            return None
        if self._all_dirty:
            self._all_words = list(self.counts.keys())
            self._all_dirty = False
        return rng.choice(self._all_words)

    def sample_pos_filtered(self, tag: str, allowed: set[str],
                            rng: random.Random) -> str | None:
        """Sample from a tag bucket, restricted to ``allowed`` words.

        Used by the agreement-aware grammar builder so that, e.g.,
        ``"i"`` can pick from ``{"am","was","do","did",...}`` rather
        than the full AUX bucket.
        """
        bucket = self.by_pos.get(tag)
        if not bucket:
            return None
        # Intersect at sample time -- typically O(min(bucket, allowed)).
        if len(allowed) < len(bucket):
            cand = [w for w in allowed if w in bucket]
        else:
            cand = [w for w in bucket if w in allowed]
        if not cand:
            return None
        return rng.choice(cand)
