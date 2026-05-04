"""Phase 10A: corpus-backed collocation scorer.

Scores whether adjacent words and short dependency-ish pairs are
likely English. Three layered signals:

1. A small curated list of good and bad collocations seeded from the
   project's own bad samples and the README accept-cases.
2. Optional external n-gram JSONL: each line ``{"ngram": [w1, w2],
   "score": <float>}`` where the score is interpreted as a log-prob-ish
   number; positive = expected, negative = unexpected.
3. wordfreq Zipf as a per-unigram fallback. Penalises pairs where
   either word is a rarity, since rare-rare combinations dominate the
   word-salad failure mode.

The scorer never needs internet at runtime: the curated table ships
with the package. ``--ngram-model PATH`` is optional and additive.
"""

from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------- #
# Curated collocations                                                   #
# ---------------------------------------------------------------------- #

# Pairs that read like real English; reward +1 each.
GOOD_COLLOCATIONS = frozenset({
    # ADJ + NOUN
    ("ancient", "machine"), ("quiet", "river"), ("silver", "branch"),
    ("broken", "window"), ("patient", "engineer"), ("careful", "witness"),
    ("old", "bee"), ("big", "river"), ("small", "bird"),
    ("warm", "summer"), ("cold", "winter"), ("dark", "night"),
    ("tall", "tree"), ("loud", "voice"), ("good", "story"),
    ("hot", "sun"), ("cold", "water"), ("dry", "field"),
    ("clean", "room"), ("safe", "house"),
    # NOUN + VERB (subject + verb)
    ("river", "carried"), ("river", "flows"), ("bird", "flew"),
    ("dog", "ran"), ("cat", "sat"), ("man", "walked"),
    ("engineer", "repaired"), ("witness", "described"),
    ("woman", "spoke"), ("child", "smiled"), ("worker", "built"),
    ("farmer", "planted"), ("teacher", "explained"),
    # VERB + NOUN (verb + object)
    ("carried", "branch"), ("carried", "water"), ("carried", "load"),
    ("repaired", "machine"), ("described", "window"),
    ("opened", "door"), ("closed", "book"), ("read", "book"),
    ("ate", "bread"), ("ate", "meat"),
    ("crossed", "river"), ("climbed", "tree"), ("watched", "bird"),
    ("planted", "tree"), ("painted", "wall"),
    # PREP + ART
    ("through", "the"), ("across", "the"), ("over", "the"),
    ("along", "the"), ("under", "the"), ("near", "the"),
    ("into", "the"), ("from", "the"), ("with", "the"),
    # PRON + AUX/VERB
    ("she", "is"), ("he", "is"), ("we", "are"), ("they", "are"),
    ("she", "was"), ("he", "was"), ("they", "were"),
})

# Pairs that read like nonsense or business jargon. Penalise -1 each.
BAD_COLLOCATIONS = frozenset({
    # Phase 9 outputs
    ("box", "believing"), ("bonus", "grilling"), ("pond", "son"),
    ("anthropological", "arm"), ("societal", "fox"), ("neonatal", "moon"),
    # Generic anti-patterns
    ("rock", "thinks"), ("cup", "loves"), ("table", "speaks"),
    ("idea", "ate"), ("hope", "ran"), ("peace", "carried"),
    # Article-mass
    ("a", "water"), ("a", "fire"), ("a", "music"),
    # Awkward/business prepositions seen in the wild
    ("ran", "per"), ("walked", "per"),
})


# Subject classes that don't act on the world as physical agents.
ABSTRACT_SUBJECTS = frozenset({
    "idea", "hope", "fear", "love", "peace", "war", "joy", "reason",
    "cause", "result", "thing", "way", "time", "life", "death",
    "dream", "year", "month", "week", "hour", "minute", "second",
    "color", "shape", "size", "story", "music", "noise", "sound",
})

# Physical verbs that need a physical/animate subject.
PHYSICAL_ACTION_VERBS = frozenset({
    "ran", "walked", "jumped", "climbed", "swam", "flew", "rode",
    "drove", "carried", "dropped", "kicked", "pushed", "pulled",
    "lifted", "threw", "caught", "ate", "drank", "cooked",
    "built", "painted", "broke", "fixed", "opened", "closed",
})


def _try_wordfreq():
    try:
        import wordfreq  # type: ignore
        return wordfreq
    except ImportError:
        return None


def load_ngram_model(path: str | None) -> dict[tuple[str, str], float]:
    """Load an optional bigram model from JSONL.

    Each line: ``{"ngram": [w1, w2], "score": <float>}``. Score >0 is
    "expected", <0 is "unexpected"; we add it as-is to the running
    collocation score (capped later).
    """
    out: dict[tuple[str, str], float] = {}
    if not path:
        return out
    p = Path(path)
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ng = rec.get("ngram")
            sc = rec.get("score")
            if isinstance(ng, list) and len(ng) == 2 and isinstance(sc, (int, float)):
                out[(ng[0].lower(), ng[1].lower())] = float(sc)
    return out


class CollocationScorer:
    """0..100 plausibility score for adjacent and content-pair fits."""

    @staticmethod
    def score(cand,
              ngram_model: dict[tuple[str, str], float] | None = None) -> int:
        words = [w.lower() for w in cand.words]
        pos = cand.pos
        n = len(words)
        if n < 2:
            return 50

        s = 50.0

        wf = _try_wordfreq()
        zipf = wf.zipf_frequency if wf is not None else None

        # Adjacent pair scan.
        for i in range(n - 1):
            a, b = words[i], words[i + 1]
            if (a, b) in GOOD_COLLOCATIONS:
                s += 8
            elif (a, b) in BAD_COLLOCATIONS:
                s -= 15
            if ngram_model is not None:
                bonus = ngram_model.get((a, b))
                if bonus is not None:
                    # Cap external bonuses so a single huge model entry
                    # can't blow the score out.
                    s += max(-10.0, min(10.0, bonus))
            # Frequency penalty: very rare paired with very rare.
            if zipf is not None:
                za, zb = zipf(a, "en"), zipf(b, "en")
                if za < 1.5 and zb < 1.5:
                    s -= 5
                elif za >= 4.5 and zb >= 4.5:
                    s += 1

        # Subject-verb mismatch: abstract noun + physical verb.
        first_subj = next((i for i, p in enumerate(pos)
                          if p in ("NOUN", "PRON")), -1)
        first_verb = next((i for i, p in enumerate(pos) if p == "VERB"), -1)
        if 0 <= first_subj < first_verb:
            sw = words[first_subj]
            vw = words[first_verb]
            if sw in ABSTRACT_SUBJECTS and vw in PHYSICAL_ACTION_VERBS:
                s -= 12

        # Content-word repetition penalty (extra on top of readability):
        # collocation cares more because repetition implies the build
        # didn't really pick *English* word combinations.
        content = [w for w, p in zip(words, pos)
                   if p in ("NOUN", "VERB", "ADJ", "ADV")]
        seen: set[str] = set()
        for w in content:
            if w in seen:
                s -= 4
            seen.add(w)

        return int(round(max(0.0, min(100.0, s))))
