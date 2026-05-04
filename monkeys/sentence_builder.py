"""Sentence candidate generator with multiple strategies.

Strategies (selected at random per call when in pool/hybrid mode):

1. ``_build_template`` -- pick a fixed POS template, fill each slot.
2. ``_build_phrase``   -- walk the phrase Markov until a sentence emerges.
3. ``_build_grammar``  -- recursive NP/VP/PP mini-grammar; the cleanest
   structural shape we can produce without a real parser.
4. ``_build_random``   -- sample words uniformly, tag in place; novelty.

Stream mode (``build_stream``) is different in kind: rather than draw
from the pool, it scores a window of recently-discovered words in their
arrival order. Hybrid mode flips between pool and stream.
"""

from __future__ import annotations

import collections
import random

from .pos import PHRASE_NEXT, TEMPLATES, POSGuesser
from .scoring import SentenceCandidate
from .word_pool import WordPool

# Possessive determiners that work in NP -> POSS NOUN. These are tagged
# PRON by the guesser, so we list them explicitly here.
_POSS_DETS = ("my", "your", "his", "her", "its", "our", "their")


class SentenceBuilder:
    def __init__(self, pool: WordPool, pos: POSGuesser,
                 rng: random.Random) -> None:
        self.pool = pool
        self.pos = pos
        self.rng = rng
        # Stream-mode buffer: last N valid words in arrival order.
        # Maintained externally via append_stream().
        self.stream: collections.deque[str] = collections.deque(maxlen=400)

    # ------------------------------------------------------------------ #
    # Pool-mode entrypoint                                               #
    # ------------------------------------------------------------------ #

    def build(self) -> SentenceCandidate | None:
        r = self.rng.random()
        if r < 0.40:
            return self._build_template()
        if r < 0.65:
            return self._build_grammar()
        if r < 0.90:
            return self._build_phrase()
        return self._build_random()

    # ------------------------------------------------------------------ #
    # Stream-mode entrypoint                                             #
    # ------------------------------------------------------------------ #

    def append_stream(self, words: list[str]) -> None:
        self.stream.extend(words)

    def build_stream(self) -> SentenceCandidate | None:
        """Score a window of just-discovered words in their arrival order.

        Stream sentences are usually word-salad-ish, but every now and
        then the random arrival order produces a sentence that the
        recombination strategies would never assemble.
        """
        if len(self.stream) < 3:
            return None
        n = self.rng.randint(3, min(9, len(self.stream)))
        # Pick a random starting offset within the buffer for variety.
        max_start = len(self.stream) - n
        start = self.rng.randint(0, max_start) if max_start > 0 else 0
        # deque slicing is awkward; convert just the window.
        snap = list(self.stream)[start:start + n]
        pos_seq = [self.pos.guess(w) for w in snap]
        return SentenceCandidate(words=snap, pos=pos_seq,
                                 template_name="stream")

    # ------------------------------------------------------------------ #
    # Strategy implementations                                           #
    # ------------------------------------------------------------------ #

    def _build_template(self) -> SentenceCandidate | None:
        template = self.rng.choice(TEMPLATES)
        words: list[str] = []
        pos_seq: list[str] = []
        for tag in template:
            w = self.pool.sample_pos(tag, self.rng)
            if w is None:
                return None
            words.append(w)
            pos_seq.append(tag)
        name = "tpl:" + "-".join(template)
        return SentenceCandidate(words=words, pos=pos_seq, template_name=name)

    def _build_phrase(self) -> SentenceCandidate | None:
        starters = ["ART", "PRON", "NOUN", "ART"]
        cur = self.rng.choice(starters)
        target_len = self.rng.randint(4, 9)
        words: list[str] = []
        pos_seq: list[str] = []
        for _ in range(target_len):
            w = self.pool.sample_pos(cur, self.rng)
            if w is None:
                return None
            words.append(w)
            pos_seq.append(cur)
            nexts = PHRASE_NEXT.get(cur)
            if not nexts:
                break
            cur = self.rng.choice(nexts)
        if len(words) < 3:
            return None
        return SentenceCandidate(words=words, pos=pos_seq,
                                 template_name="phrase")

    def _build_random(self) -> SentenceCandidate | None:
        n = self.rng.randint(3, 12)
        words: list[str] = []
        pos_seq: list[str] = []
        for _ in range(n):
            w = self.pool.random_word(self.rng)
            if w is None:
                return None
            words.append(w)
            pos_seq.append(self.pos.guess(w))
        return SentenceCandidate(words=words, pos=pos_seq,
                                 template_name="random")

    # -- mini grammar (NP, VP, PP) -- #

    def _build_grammar(self) -> SentenceCandidate | None:
        """S -> NP VP [PP] | NP AUX (ADJ | NP)."""
        np = self._np()
        if np is None:
            return None
        if self.rng.random() < 0.18:
            # NP AUX (ADJ | NP) -- "the cat is happy"
            aux = self.pool.sample_pos("AUX", self.rng)
            if aux is None:
                return None
            words, ptags = list(np[0]), list(np[1])
            words.append(aux)
            ptags.append("AUX")
            if self.rng.random() < 0.6:
                adj = self.pool.sample_pos("ADJ", self.rng)
                if adj is None:
                    return None
                words.append(adj)
                ptags.append("ADJ")
            else:
                np2 = self._np()
                if np2 is None:
                    return None
                words.extend(np2[0])
                ptags.extend(np2[1])
            return SentenceCandidate(words=words, pos=ptags,
                                     template_name="grammar:NP-AUX-X")

        vp = self._vp()
        if vp is None:
            return None
        words = list(np[0]) + list(vp[0])
        ptags = list(np[1]) + list(vp[1])
        if self.rng.random() < 0.45:
            pp = self._pp()
            if pp is not None:
                words.extend(pp[0])
                ptags.extend(pp[1])
        return SentenceCandidate(words=words, pos=ptags,
                                 template_name="grammar:NP-VP")

    def _np(self) -> tuple[list[str], list[str]] | None:
        """NP -> ART [ADJ] NOUN | PRON | POSS NOUN."""
        r = self.rng.random()
        if r < 0.65:
            art = self.pool.sample_pos("ART", self.rng)
            if art is None:
                return None
            words = [art]
            ptags = ["ART"]
            if self.rng.random() < 0.30:
                adj = self.pool.sample_pos("ADJ", self.rng)
                if adj is not None:
                    words.append(adj)
                    ptags.append("ADJ")
            n = self.pool.sample_pos("NOUN", self.rng)
            if n is None:
                return None
            words.append(n)
            ptags.append("NOUN")
            return words, ptags
        if r < 0.85:
            # Bare subject pronoun.
            for _ in range(8):
                p = self.pool.sample_pos("PRON", self.rng,
                                         prefer_frequent=False)
                if p is None:
                    return None
                if p in ("i", "you", "he", "she", "it", "we", "they"):
                    return [p], ["PRON"]
            return None
        # POSS NOUN.
        det = self.rng.choice(_POSS_DETS)
        if det not in self.pool.counts:
            return None
        n = self.pool.sample_pos("NOUN", self.rng)
        if n is None:
            return None
        return [det, n], ["PRON", "NOUN"]

    def _vp(self) -> tuple[list[str], list[str]] | None:
        """VP -> [AUX] VERB [NP] [ADV]."""
        words: list[str] = []
        ptags: list[str] = []
        if self.rng.random() < 0.35:
            aux = self.pool.sample_pos("AUX", self.rng)
            if aux is None:
                return None
            words.append(aux)
            ptags.append("AUX")
        v = self.pool.sample_pos("VERB", self.rng)
        if v is None:
            return None
        words.append(v)
        ptags.append("VERB")
        if self.rng.random() < 0.45:
            np2 = self._np()
            if np2 is not None:
                words.extend(np2[0])
                ptags.extend(np2[1])
        elif self.rng.random() < 0.40:
            adv = self.pool.sample_pos("ADV", self.rng)
            if adv is not None:
                words.append(adv)
                ptags.append("ADV")
        return words, ptags

    def _pp(self) -> tuple[list[str], list[str]] | None:
        """PP -> PREP NP."""
        prep = self.pool.sample_pos("PREP", self.rng)
        if prep is None:
            return None
        np = self._np()
        if np is None:
            return None
        return [prep] + np[0], ["PREP"] + np[1]
