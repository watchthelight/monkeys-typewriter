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

from .features import (
    DO_SUPPORT_AUX,
    MODAL_AUX,
    MOTION_PREPS,
    MOTION_VERBS,
    PERFECT_AUX,
    PROGRESSIVE_AUX,
    _looks_gerund,
    _looks_past,
    _looks_plural,
)
from .pos import PHRASE_NEXT, TEMPLATES, POSGuesser, verb_categories
from .scoring import SentenceCandidate
from .word_pool import WordPool

# Possessive determiners that work in NP -> POSS NOUN. These are tagged
# PRON by the guesser, so we list them explicitly here.
_POSS_DETS = ("my", "your", "his", "her", "its", "our", "their")

# Subject feature -> allowed AUX set, for agreement-aware VP build.
# Keys: ("number", "person") -> auxiliaries that agree with that subject.
_AUX_BY_FEATURES: dict[tuple[str, int], frozenset[str]] = {
    ("sg", 1): frozenset({
        "am", "was", "have", "had", "do", "did",
        "can", "could", "will", "would",
        "may", "might", "must", "shall", "should",
    }),
    ("sg", 3): frozenset({
        "is", "was", "has", "had", "does", "did",
        "can", "could", "will", "would",
        "may", "might", "must", "should",
    }),
    ("pl", 1): frozenset({
        "are", "were", "have", "had", "do", "did",
        "can", "could", "will", "would",
        "may", "might", "must", "should",
    }),
    ("pl", 3): frozenset({
        "are", "were", "have", "had", "do", "did",
        "can", "could", "will", "would",
        "may", "might", "must", "should",
    }),
    # 2nd person ("you") takes plural-style agreement regardless of number.
    ("any", 2): frozenset({
        "are", "were", "have", "had", "do", "did",
        "can", "could", "will", "would",
        "may", "might", "must", "should",
    }),
}

_PRONOUN_FEATURES: dict[str, tuple[str, int]] = {
    "i": ("sg", 1), "we": ("pl", 1),
    "you": ("any", 2),
    "he": ("sg", 3), "she": ("sg", 3), "it": ("sg", 3),
    "they": ("pl", 3),
}


def _noun_features(noun: str) -> tuple[str, int]:
    """Heuristic number/person for a bare noun. Plural-s -> plural; else
    treat as singular. Always 3rd person."""
    if (len(noun) > 3 and noun.endswith("s")
            and not noun.endswith("ss")):
        return ("pl", 3)
    return ("sg", 3)


def _aux_for_features(features: tuple[str, int]) -> frozenset[str]:
    """Return the allowed AUX set for the given subject features.

    Plural agreement covers both (pl, 1) and (pl, 3); 2nd-person 'you'
    takes plural-style auxiliaries regardless of true number.
    """
    return _AUX_BY_FEATURES.get(features, _AUX_BY_FEATURES[("pl", 3)])


class SentenceBuilder:
    def __init__(self, pool: WordPool, pos: POSGuesser,
                 rng: random.Random,
                 grammar_version: int = 2) -> None:
        self.pool = pool
        self.pos = pos
        self.rng = rng
        self.grammar_version = grammar_version
        # Stream-mode buffer: last N valid words in arrival order.
        # Maintained externally via append_stream().
        self.stream: collections.deque[str] = collections.deque(maxlen=400)

    # -- feature-aware sampling helpers (Phase 9D) -- #

    def _sample_filtered(self, tag: str, predicate, n_tries: int = 8):
        last = None
        for _ in range(n_tries):
            w = self.pool.sample_pos(tag, self.rng)
            if w is None:
                return None
            last = w
            if predicate(w):
                return w
        # Couldn't satisfy filter; return last sample (best effort).
        return last

    def _sample_singular_noun(self):
        if self.grammar_version == 1:
            return self.pool.sample_pos("NOUN", self.rng)
        return self._sample_filtered(
            "NOUN", lambda w: not _looks_plural(w),
        )

    def _sample_base_verb(self):
        if self.grammar_version == 1:
            return self.pool.sample_pos("VERB", self.rng)
        return self._sample_filtered(
            "VERB",
            lambda w: not _looks_past(w) and not _looks_gerund(w),
        )

    def _sample_motion_prep(self):
        if self.grammar_version == 1:
            return self.pool.sample_pos("PREP", self.rng)
        return self._sample_filtered(
            "PREP", lambda w: w in MOTION_PREPS,
        )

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

    # -- mini grammar (NP, VP, PP) -- agreement-aware -- #

    def _build_grammar(self) -> SentenceCandidate | None:
        """S -> NP VP [PP] | NP linking-AUX (ADJ | NP).

        ``_np`` returns ``(words, pos, features)`` where features is the
        agreement tuple. ``_vp`` consumes the features so the auxiliary
        and verb selection match the subject.
        """
        np = self._np()
        if np is None:
            return None
        np_words, np_pos, features = np

        if self.rng.random() < 0.20:
            # NP AUX (ADJ | NP). Linking-only AUX, agreement-aware.
            allowed = _aux_for_features(features) & {
                "is", "am", "are", "was", "were", "seems", "seem",
                "feels", "feel", "looks", "look", "sounds", "sound",
            }
            if not allowed:
                allowed = _aux_for_features(features)
            aux = self.pool.sample_pos_filtered("AUX", set(allowed), self.rng)
            if aux is None:
                return None
            words = list(np_words) + [aux]
            ptags = list(np_pos) + ["AUX"]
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

        vp = self._vp(features)
        if vp is None:
            return None
        words = list(np_words) + list(vp[0])
        ptags = list(np_pos) + list(vp[1])
        if self.rng.random() < 0.40:
            pp = self._pp()
            if pp is not None:
                words.extend(pp[0])
                ptags.extend(pp[1])
        return SentenceCandidate(words=words, pos=ptags,
                                 template_name="grammar:NP-VP")

    def _np(self):
        """NP -> ART [ADJ] NOUN | PRON | POSS NOUN.

        Returns ``(words, pos, (number, person))`` or None.
        """
        r = self.rng.random()
        if r < 0.62:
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
            # Phase 9D: when the article is "a"/"an", demand a singular
            # noun. Avoids "a senators" / "an inches".
            if self.grammar_version >= 2 and art in ("a", "an"):
                n = self._sample_singular_noun()
            else:
                n = self.pool.sample_pos("NOUN", self.rng)
            if n is None:
                return None
            words.append(n)
            ptags.append("NOUN")
            return words, ptags, _noun_features(n)
        if r < 0.85:
            # Bare subject pronoun.
            for _ in range(8):
                p = self.pool.sample_pos("PRON", self.rng,
                                         prefer_frequent=False)
                if p is None:
                    return None
                if p in _PRONOUN_FEATURES:
                    return [p], ["PRON"], _PRONOUN_FEATURES[p]
            return None
        # POSS NOUN. Possessive determiner doesn't change agreement; the
        # NOUN dictates number/person.
        det = self.rng.choice(_POSS_DETS)
        if det not in self.pool.counts:
            return None
        n = self.pool.sample_pos("NOUN", self.rng)
        if n is None:
            return None
        return [det, n], ["PRON", "NOUN"], _noun_features(n)

    def _vp(self, features: tuple[str, int]) -> tuple[list[str], list[str]] | None:
        """VP -> [AUX] VERB [NP|ADV|PP] -- shape depends on verb category.

        Auxiliaries are filtered by subject features. Verbs are picked
        first; the verb's subcategory then determines whether the VP
        takes a direct object, an adverb, or nothing.
        """
        words: list[str] = []
        ptags: list[str] = []
        chosen_aux: str | None = None
        if self.rng.random() < 0.30:
            allowed = _aux_for_features(features)
            aux = self.pool.sample_pos_filtered(
                "AUX", set(allowed), self.rng,
            )
            if aux is None:
                return None
            words.append(aux)
            ptags.append("AUX")
            chosen_aux = aux
        # Phase 9D: pick the verb form that agrees with the auxiliary.
        if self.grammar_version >= 2 and chosen_aux is not None:
            if chosen_aux in DO_SUPPORT_AUX or chosen_aux in MODAL_AUX:
                v = self._sample_base_verb()
            elif chosen_aux in PROGRESSIVE_AUX:
                v = self._sample_filtered(
                    "VERB", lambda w: _looks_gerund(w) or _looks_past(w),
                )
            elif chosen_aux in PERFECT_AUX:
                v = self._sample_filtered("VERB", _looks_past)
            else:
                v = self.pool.sample_pos("VERB", self.rng)
        else:
            v = self.pool.sample_pos("VERB", self.rng)
        if v is None:
            return None
        words.append(v)
        ptags.append("VERB")

        cats = verb_categories(v)
        if "transitive" in cats and self.rng.random() < 0.55:
            np2 = self._np()
            if np2 is not None:
                words.extend(np2[0])
                ptags.extend(np2[1])
        elif "intransitive" in cats and self.rng.random() < 0.40:
            adv = self.pool.sample_pos("ADV", self.rng)
            if adv is not None:
                words.append(adv)
                ptags.append("ADV")
        # Phase 9D: motion verbs prefer motion prepositions; followed
        # by a noun phrase via PP. Skip in v1 to preserve old behaviour.
        elif (self.grammar_version >= 2 and v in MOTION_VERBS
              and self.rng.random() < 0.45):
            prep = self._sample_motion_prep()
            if prep is not None:
                words.append(prep)
                ptags.append("PREP")
                np_pp = self._np()
                if np_pp is not None:
                    words.extend(np_pp[0])
                    ptags.extend(np_pp[1])
        elif "linking" in cats:
            # Linking VP usually wants ADJ or NP complement.
            if self.rng.random() < 0.6:
                adj = self.pool.sample_pos("ADJ", self.rng)
                if adj is not None:
                    words.append(adj)
                    ptags.append("ADJ")
            else:
                np2 = self._np()
                if np2 is not None:
                    words.extend(np2[0])
                    ptags.extend(np2[1])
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
