"""Sentence candidate plus the scoring rubrics.

Five orthogonal 0..100 scores describe each candidate:

- ``grammar``       (``GrammarScorer``) -- structural shape: subject/verb
  presence, article/prep phrasing, length, no impossible adjacents.
- ``readability``   (``ReadabilityScorer``) -- whether it reads: bigram
  quality, pronoun agreement, content-word repetition, unknown density.
- ``coherence``     (``CoherenceScorer``) -- internal consistency:
  bigram-quality ratio + word-uniqueness ratio.
- ``novelty``       (``NoveltyScorer``) -- inverse-frequency from the
  word pool. A sentence built from rare words scores higher.
- ``interestingness`` (``compute_interest``) -- a weighted blend that
  rewards "structurally sound but not too plain".

``GrammarScorer.render`` also enforces a/an article agreement when
producing the human-readable form.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass

_VOWELS = frozenset("aeiou")


@dataclass
class SentenceCandidate:
    words: list[str]
    pos: list[str]
    template_name: str
    score: int = 0
    read_score: int = 0
    coherence_score: int = 0
    novelty_score: int = 0
    semantic_score: int = 0
    imageability_score: int = 0
    interest_score: int = 0
    collocation_score: int = 0   # Phase 10A
    semantic_role_score: int = 0  # Phase 10B
    fog_score: float = 0.0
    avg_word_len: float = 0.0
    avg_content_word_len: float = 0.0
    long_word_count: int = 0
    complex_word_count: int = 0
    # Phase 8D: source-purity bookkeeping. source_mode comes from
    # cfg.lexicon_mode at scoring time; the word counts are computed
    # against the WordPool's discovered/seeded splits.
    source_mode: str = ""
    discovered_word_count: int = 0
    seeded_word_count: int = 0
    discovered_content_word_count: int = 0
    seeded_content_word_count: int = 0
    discovered_ratio: float = 0.0
    final_score: int = 0  # Phase 9G
    classification: str = ""
    rendered: str = ""  # cached display form -- set once by attempt_sentences

    @property
    def text(self) -> str:
        return " ".join(self.words)


class GrammarScorer:
    @staticmethod
    def score(cand: SentenceCandidate) -> int:
        words = cand.words
        pos = cand.pos
        n = len(words)
        s = 30  # neutral starting point

        if 3 <= n <= 9:
            s += 10
        elif 10 <= n <= 12:
            s += 5
        elif n == 2:
            s -= 5
        else:
            s -= 15

        has_subject = any(p in ("PRON", "NOUN") for p in pos[: max(2, n // 2 + 1)])
        has_verb = any(p in ("VERB", "AUX") for p in pos)
        if has_subject:
            s += 15
        if has_verb:
            s += 15

        if has_subject and has_verb:
            first_subj = next((i for i, p in enumerate(pos)
                              if p in ("PRON", "NOUN")), -1)
            first_verb = next((i for i, p in enumerate(pos)
                              if p in ("VERB", "AUX")), -1)
            if 0 <= first_subj < first_verb:
                s += 10

        for i, p in enumerate(pos):
            if p == "ART":
                if i + 1 < n and pos[i + 1] == "NOUN":
                    s += 5
                elif i + 2 < n and pos[i + 1] == "ADJ" and pos[i + 2] == "NOUN":
                    s += 5
                else:
                    s -= 6

        for i, p in enumerate(pos):
            if p == "PREP":
                if i + 1 < n and pos[i + 1] in ("NOUN", "PRON", "ART"):
                    s += 5
                else:
                    s -= 5

        if len(set(words)) < n - 1:
            s -= 10

        for i in range(n - 1):
            a, b = pos[i], pos[i + 1]
            if a == "ART" and b == "ART":
                s -= 8
            if a == "PREP" and b == "PREP":
                s -= 8
            if a == "ART" and b == "VERB":
                s -= 5
            if a == "ART" and b == "PREP":
                s -= 5
            if a == "CONJ" and b == "CONJ":
                s -= 6

        unk = pos.count("UNK")
        if unk == 0:
            s += 8
        elif unk >= max(2, n // 2):
            s -= 10

        if pos and pos[0] == "VERB":
            s -= 3

        if pos and pos[-1] in ("NOUN", "ADV"):
            s += 3

        return max(0, min(100, s))

    @staticmethod
    def classify(score: int) -> str:
        if score < 30:
            return "nonsense"
        if score < 50:
            return "word_salad"
        if score < 70:
            return "weak_phrase"
        if score < 85:
            return "plausible_sentence"
        return "strong_sentence"

    @staticmethod
    def render(words: list[str]) -> str:
        """Cap, punctuate, and fix a/an article agreement."""
        if not words:
            return ""
        # Article agreement: "a" before consonant-initial words, "an"
        # before vowel-initial words. Case is preserved on the surface
        # via the capitalisation pass below.
        fixed = list(words)
        for i, w in enumerate(fixed):
            if w in ("a", "an") and i + 1 < len(fixed):
                nxt = fixed[i + 1]
                if nxt and nxt[0] in _VOWELS:
                    fixed[i] = "an"
                else:
                    fixed[i] = "a"
        text = " ".join(fixed)
        text = text[0].upper() + text[1:]
        if not text.endswith((".", "!", "?")):
            text += "."
        return text


class ReadabilityScorer:
    PRON_AUX_OK: dict[str, set[str]] = {
        "i": {"am", "was", "have", "had", "do", "did", "can", "could",
              "will", "would", "may", "might", "must", "shall", "should"},
        "he": {"is", "was", "has", "had", "does", "did", "can", "could",
               "will", "would", "may", "might", "must", "should"},
        "she": {"is", "was", "has", "had", "does", "did", "can", "could",
                "will", "would", "may", "might", "must", "should"},
        "it": {"is", "was", "has", "had", "does", "did", "can", "could",
               "will", "would", "may", "might", "must", "should"},
        "we": {"are", "were", "have", "had", "do", "did", "can", "could",
               "will", "would", "may", "might", "must", "should"},
        "they": {"are", "were", "have", "had", "do", "did", "can", "could",
                 "will", "would", "may", "might", "must", "should"},
        "you": {"are", "were", "have", "had", "do", "did", "can", "could",
                "will", "would", "may", "might", "must", "should"},
    }

    GOOD_BIGRAMS: set[tuple[str, str]] = {
        ("ART", "NOUN"), ("ART", "ADJ"),
        ("ADJ", "NOUN"),
        ("NOUN", "VERB"), ("NOUN", "AUX"),
        ("NOUN", "PREP"), ("NOUN", "CONJ"),
        ("AUX", "VERB"), ("AUX", "ADJ"), ("AUX", "ART"),
        ("AUX", "PREP"), ("AUX", "ADV"),
        ("VERB", "ART"), ("VERB", "NOUN"),
        ("VERB", "ADV"), ("VERB", "PREP"), ("VERB", "CONJ"),
        ("PREP", "ART"), ("PREP", "NOUN"), ("PREP", "PRON"),
        ("PRON", "VERB"), ("PRON", "AUX"),
        ("CONJ", "ART"), ("CONJ", "PRON"),
        ("CONJ", "NOUN"), ("CONJ", "VERB"),
        ("ADV", "VERB"), ("ADV", "ADJ"),
    }

    BAD_BIGRAMS: set[tuple[str, str]] = {
        ("ART", "VERB"), ("ART", "AUX"), ("ART", "PREP"),
        ("ART", "CONJ"), ("ART", "ART"),
        ("PREP", "PREP"), ("PREP", "VERB"), ("PREP", "AUX"),
        ("PREP", "CONJ"),
        ("PRON", "ART"), ("PRON", "NOUN"), ("PRON", "PRON"),
        ("VERB", "VERB"), ("VERB", "AUX"),
        ("AUX", "AUX"),
        ("CONJ", "CONJ"), ("CONJ", "PREP"),
        ("ADJ", "VERB"), ("ADJ", "AUX"),
    }

    CONTENT_TAGS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})
    OBJECT_PRONS = frozenset({"me", "him", "us", "them"})
    POSS_DETS = frozenset({"my", "your", "his", "its", "our", "their", "her"})
    SUBJECT_PRONS = frozenset({"i", "you", "he", "she", "it", "we", "they"})

    @classmethod
    def score(cls, cand: SentenceCandidate) -> int:
        words = cand.words
        pos = cand.pos
        n = len(words)
        if n < 3:
            return 10
        if n > 14:
            return 25

        s = 50

        # Bigram quality. Possessive determiners are tagged PRON but
        # behave like ARTs; treat their following bigram by determiner
        # rules and let the dedicated POSS_DET block penalise misuse.
        good = bad = 0
        for i in range(n - 1):
            if pos[i] == "PRON" and words[i] in cls.POSS_DETS:
                if pos[i + 1] in ("NOUN", "ADJ"):
                    good += 1
                continue
            bg = (pos[i], pos[i + 1])
            if bg in cls.GOOD_BIGRAMS:
                good += 1
            elif bg in cls.BAD_BIGRAMS:
                bad += 1
        s += good * 5
        s -= bad * 10

        # Pronoun-auxiliary agreement.
        for i in range(n - 1):
            if pos[i] == "PRON" and pos[i + 1] == "AUX":
                allowed = cls.PRON_AUX_OK.get(words[i])
                if allowed is not None and words[i + 1] not in allowed:
                    s -= 25

        # Object pronouns can never be subjects.
        for i in range(n - 1):
            if words[i] in cls.OBJECT_PRONS and pos[i + 1] in ("AUX", "VERB"):
                s -= 25

        # Possessive determiners must lead a noun phrase.
        for i in range(n):
            if words[i] in cls.POSS_DETS:
                if i + 1 >= n:
                    s -= 12
                    continue
                nxt = pos[i + 1]
                if nxt == "NOUN":
                    pass
                elif nxt == "ADJ" and i + 2 < n and pos[i + 2] == "NOUN":
                    pass
                else:
                    s -= 15

        # Content-word repetition (the anti-loop heuristic).
        content = [w for w, p in zip(words, pos) if p in cls.CONTENT_TAGS]
        if content:
            counter = collections.Counter(content)
            for _w, c in counter.items():
                if c >= 3:
                    s -= 25
                elif c == 2:
                    s -= 8

        unk = pos.count("UNK")
        if unk == 0:
            s += 5
        elif unk >= 2:
            s -= 12 * (unk - 1)

        verb_count = pos.count("VERB")
        if verb_count >= 2 and "CONJ" not in pos:
            s -= 10

        first_subj = next((i for i, p in enumerate(pos)
                          if p in ("NOUN", "PRON")), -1)
        first_verb = next((i for i, p in enumerate(pos)
                          if p in ("VERB", "AUX")), -1)
        if 0 <= first_subj < first_verb:
            s += 8
        elif first_verb >= 0 and first_subj < 0:
            s -= 10

        if first_verb < 0:
            s -= 18

        return max(0, min(100, s))

    @staticmethod
    def label(score: int) -> str:
        if score < 30:
            return "unreadable"
        if score < 50:
            return "rough"
        if score < 70:
            return "passable"
        if score < 85:
            return "readable"
        return "fluent"


class CoherenceScorer:
    """How well do adjacent items belong together?

    Combines bigram-quality density (good - bad / (n-1)) with the ratio
    of unique words. Insensitive to length on its own, but length-driven
    quality penalties are picked up by the bigram component.
    """

    @staticmethod
    def score(cand: SentenceCandidate) -> int:
        n = len(cand.pos)
        if n < 2:
            return 0
        good = bad = 0
        for i in range(n - 1):
            bg = (cand.pos[i], cand.pos[i + 1])
            if bg in ReadabilityScorer.GOOD_BIGRAMS:
                good += 1
            elif bg in ReadabilityScorer.BAD_BIGRAMS:
                bad += 1
        # bigram component in [-1, 1] then normalised to [0, 1]
        bigram = (good - bad) / (n - 1)
        bigram_norm = max(0.0, min(1.0, (bigram + 1.0) / 2.0))
        unique_ratio = len(set(cand.words)) / n
        score = 0.6 * bigram_norm + 0.4 * unique_ratio
        return int(round(100 * score))


class NoveltyScorer:
    """Inverse pool-frequency: a sentence built from rare words scores
    higher. Words absent from the pool count as the rarest possible.

    Tradeoff: novelty is brittle early in a run when the pool is small
    and every word is rare. Worth interpreting alongside the other
    scores rather than alone.
    """

    @staticmethod
    def score(cand: SentenceCandidate, pool_counts: dict[str, int]) -> int:
        n = len(cand.words)
        if n == 0:
            return 0
        # 1 / sqrt(freq) for each word; freq=1 if not in pool.
        total = 0.0
        for w in cand.words:
            f = max(1, pool_counts.get(w, 0))
            total += 1.0 / math.sqrt(f)
        avg_inv = total / n  # in (0, 1]
        # Clamp + scale: a word seen 100 times -> 0.1; 10 times -> 0.32;
        # once -> 1.0. Most sentences will sit in 0.2..0.8.
        return int(round(100 * min(1.0, avg_inv)))


class ImageabilityScorer:
    """How concrete and visual is the sentence?

    Averaged from per-word concreteness ratings: 100 for known concrete
    nouns/verbs, 0 for known abstract ones, 50 for unknowns. Measures
    "can you picture it" rather than correctness.
    """

    @staticmethod
    def score(cand: SentenceCandidate) -> int:
        # Imported locally to avoid a circular at module-load time.
        from .pos import (
            ABSTRACT_NOUNS,
            ABSTRACT_VERBS,
            CONCRETE_NOUNS,
            CONCRETE_VERBS,
        )
        total = 0.0
        weight = 0
        for w, p in zip(cand.words, cand.pos):
            wl = w.lower()
            if p == "NOUN":
                if wl in CONCRETE_NOUNS:
                    total += 100
                elif wl in ABSTRACT_NOUNS:
                    total += 0
                else:
                    total += 50
                weight += 1
            elif p == "VERB":
                if wl in CONCRETE_VERBS:
                    total += 90
                elif wl in ABSTRACT_VERBS:
                    total += 10
                else:
                    total += 50
                weight += 1
            elif p == "ADJ":
                # Adjectives are mid-imageability by default.
                total += 55
                weight += 1
        if weight == 0:
            return 50
        return int(round(total / weight))


class SemanticScorer:
    """Type-consistency check.

    Mostly checks whether the subject is the kind of thing the verb
    expects. "the rock thinks" loses points; "the dog thinks" doesn't.
    Conservative: missing data leaves the score at the neutral 60.
    """

    @staticmethod
    def score(cand: SentenceCandidate) -> int:
        from .pos import (
            ABSTRACT_NOUNS,
            ANIMATE_NOUNS,
            ANIMATE_PRONOUNS,
            CONCRETE_NOUNS,
            CONCRETE_VERBS,
            SENTIENT_VERBS,
        )
        s = 60
        n = len(cand.words)
        if n < 2:
            return s

        # First subject (NOUN or PRON) and first true VERB.
        subj_idx = next(
            (i for i, p in enumerate(cand.pos) if p in ("NOUN", "PRON")),
            -1,
        )
        verb_idx = next(
            (i for i, p in enumerate(cand.pos) if p == "VERB"),
            -1,
        )
        if subj_idx < 0 or verb_idx < 0:
            return s
        subj_word = cand.words[subj_idx].lower()
        verb_word = cand.words[verb_idx].lower()

        # Animacy of subject. None = unknown -> no signal.
        if cand.pos[subj_idx] == "PRON":
            subj_animate: bool | None = subj_word in ANIMATE_PRONOUNS
        elif subj_word in ANIMATE_NOUNS:
            subj_animate = True
        elif subj_word in CONCRETE_NOUNS:
            subj_animate = False
        elif subj_word in ABSTRACT_NOUNS:
            subj_animate = False
        else:
            subj_animate = None

        if verb_word in SENTIENT_VERBS:
            if subj_animate is True:
                s += 18
            elif subj_animate is False:
                s -= 25  # "the rock thinks" -- funny, but lower semantic score
        elif verb_word in CONCRETE_VERBS:
            # Physical actions: animate subject preferred, but inanimate
            # is OK in many cases ("the river flows").
            if subj_animate is True:
                s += 8

        # Reward sentences that mostly stay in one register (concrete
        # subject + concrete verb, abstract subject + abstract verb).
        if subj_word in CONCRETE_NOUNS and verb_word in CONCRETE_VERBS:
            s += 5
        elif subj_word in ABSTRACT_NOUNS and verb_word in {"is", "was", "be",
                                                            "becomes",
                                                            "remains",
                                                            "seems"}:
            s += 5

        return max(0, min(100, s))


_CONTENT_TAGS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})


def annotate_source_purity(cand: SentenceCandidate,
                           discovered: dict[str, int],
                           source_mode: str) -> None:
    """Fill ``cand`` source-purity fields from a pool's discovered map.

    A word counts as 'discovered' if ``discovered.get(w, 0) > 0`` -- i.e.
    the random-text stream produced it at least once. Possessive
    determiners like 'my' that the POSGuesser tagged PRON still count
    as function words for the content/function split.
    """
    n = len(cand.words)
    if n == 0:
        cand.source_mode = source_mode
        return
    disc = 0
    disc_content = 0
    seed = 0
    seed_content = 0
    for w, p in zip(cand.words, cand.pos):
        wl = w.lower()
        if discovered.get(wl, 0) > 0:
            disc += 1
            if p in _CONTENT_TAGS:
                disc_content += 1
        else:
            seed += 1
            if p in _CONTENT_TAGS:
                seed_content += 1
    cand.source_mode = source_mode
    cand.discovered_word_count = disc
    cand.seeded_word_count = seed
    cand.discovered_content_word_count = disc_content
    cand.seeded_content_word_count = seed_content
    cand.discovered_ratio = round(disc / n, 3)


def compute_lexical_metrics(cand: SentenceCandidate,
                            syllables: dict[str, int] | None = None) -> dict:
    """Lengths, syllables, complex-word count, and Gunning Fog score.

    Uses cmudict-derived syllables when available; falls back to the
    heuristic counter from monkeys.lexicon. A "complex" word has 3+
    syllables (Fog convention).
    """
    if not cand.words:
        return {
            "fog_score": 0.0,
            "avg_word_len": 0.0,
            "avg_content_word_len": 0.0,
            "long_word_count": 0,
            "complex_word_count": 0,
        }

    # Lazy import keeps lexicon optional for the Phase 5b code paths.
    from .lexicon import syllables_heuristic
    sylmap = syllables or {}

    n_words = len(cand.words)
    total_len = 0
    content_lens: list[int] = []
    long_count = 0
    complex_count = 0
    for w, p in zip(cand.words, cand.pos):
        L = len(w)
        total_len += L
        if p in ("NOUN", "VERB", "ADJ", "ADV"):
            content_lens.append(L)
        if L >= 7:
            long_count += 1
        wl = w.lower()
        syl = sylmap.get(wl) if sylmap else None
        if syl is None:
            syl = syllables_heuristic(wl)
        if syl >= 3:
            complex_count += 1

    avg_word = total_len / n_words
    avg_content = (
        sum(content_lens) / len(content_lens) if content_lens else 0.0
    )
    # Gunning Fog: 0.4 * (words_per_sentence + 100*complex/n_words).
    fog = 0.4 * (n_words + 100.0 * complex_count / n_words)

    return {
        "fog_score": round(fog, 2),
        "avg_word_len": round(avg_word, 2),
        "avg_content_word_len": round(avg_content, 2),
        "long_word_count": long_count,
        "complex_word_count": complex_count,
    }


def compute_final_score(cand: SentenceCandidate) -> int:
    """Phase 10F: weighted blend including collocation + semantic role.

    Weights (sum to 1.0):
      interest        0.18
      collocation     0.18
      semantic_role   0.14
      semantic        0.10
      coherence       0.10
      imageability    0.08
      lexical_complex 0.06
      source_purity   0.08
      novelty (capped 0..70 so rare-rare doesn't dominate) 0.08

    Penalties:
      - 8 per UNK in pos
      - 6 if discovered_ratio < 0.20 in assisted/curated mode
      -12 if collocation < 30 (very poor adjacent fit)
      -10 if semantic_role < 30 (subject/verb mismatch)
    """
    novelty_capped = min(70, cand.novelty_score)
    base = (
        0.18 * cand.interest_score
        + 0.18 * cand.collocation_score
        + 0.14 * cand.semantic_role_score
        + 0.10 * cand.semantic_score
        + 0.10 * cand.coherence_score
        + 0.08 * cand.imageability_score
        + 0.06 * min(100, cand.long_word_count * 25
                          + cand.complex_word_count * 15)
        + 0.08 * (cand.discovered_ratio * 100)
        + 0.08 * novelty_capped
    )
    penalty = 0.0
    penalty += 8 * cand.pos.count("UNK")
    if (cand.source_mode in ("assisted", "curated")
            and cand.discovered_ratio < 0.20):
        penalty += 6
    if cand.collocation_score < 30:
        penalty += 12
    if cand.semantic_role_score < 30:
        penalty += 10
    score = base - penalty
    return int(round(max(0.0, min(100.0, score))))


def compute_interest(grammar: int, readability: int, coherence: int,
                     novelty: int, semantic: int = 60,
                     imageability: int = 50) -> int:
    """Blend six scores into a single 'interestingness' rating.

    Heavy on grammar and readability so unreadable garbage cannot ride
    novelty alone. Coherence and semantic_score boost above-baseline
    structural and type fit; novelty rewards rare words; imageability
    rewards concrete imagery over thin abstractions.
    """
    base = (
        0.25 * grammar
        + 0.25 * readability
        + 0.15 * coherence
        + 0.10 * novelty
        + 0.10 * semantic
        + 0.15 * imageability
    )
    # Floor when grammar or readability is too low: an interesting word
    # combination still has to actually parse.
    if grammar < 50 or readability < 50:
        base *= 0.5
    return int(round(min(100.0, max(0.0, base))))
