"""Word-level features: number, person, verb form, countability, animacy.

This is heuristic, not a real morphology engine. The point is to give
``phrase_validator`` and the v2 grammar builder enough information to
catch the common surface mistakes (article-number agreement, do-support,
modal + base verb) without reaching for full-fat NLP libraries.

Optional WordNet integration is supported but not required; the
fallback heuristics work standalone.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pos import (
    ANIMATE_NOUNS,
    COMMON_NOUNS,
    COMMON_VERBS,
    VERBS_TRANSITIVE,
    verb_categories,
)

# Mass nouns / uncountables. Singular form, takes "the" / no article;
# does not pluralize, does not pair with "a/an".
MASS_NOUNS = frozenset({
    "water", "fire", "earth", "air", "ice", "smoke", "rain", "snow",
    "wind", "sand", "salt", "sugar", "rice", "milk", "cheese", "meat",
    "bread", "butter", "soup", "music", "noise", "peace", "war", "light",
    "shadow", "love", "hate", "anger", "fear", "joy", "hope", "time",
    "money", "food", "wood", "stone", "metal", "iron", "gold", "silver",
    "wheat", "grass", "weather", "advice", "information", "research",
    "homework", "luggage", "furniture", "equipment", "knowledge",
    "evidence",
})


# Auxiliaries that take a base-form verb after them. "do/does/did" are
# only correct with base verbs ("did walk", not "did walked"); modals
# similarly demand base verbs.
DO_SUPPORT_AUX = frozenset({"do", "does", "did", "doesn't", "didn't"})
MODAL_AUX = frozenset({
    "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "ought",
})
BASE_FORM_AUX = DO_SUPPORT_AUX | MODAL_AUX


# Auxiliaries that take a participle / gerund instead.
PROGRESSIVE_AUX = frozenset({"is", "am", "are", "was", "were",
                              "be", "been", "being"})
PERFECT_AUX = frozenset({"have", "has", "had", "having"})


# Prepositions that play poorly in prose -- "per" looks like business
# jargon when generated next to random nouns. Block in strict modes.
AWKWARD_PREPS = frozenset({"per", "via", "vs", "circa"})


# Movement verbs prefer specific prepositions. "ran per a senators"
# is jarring because "ran" prefers to/through/into/across/from.
MOTION_VERBS = frozenset({
    "run", "ran", "walk", "walked", "go", "went", "come", "came",
    "jump", "jumped", "climb", "climbed", "swim", "swam", "fly", "flew",
    "ride", "rode", "drive", "drove", "fall", "fell", "rise", "rose",
    "leap", "leapt", "march", "marched",
})
MOTION_PREPS = frozenset({
    "to", "through", "into", "across", "toward", "from",
    "along", "past", "around", "down", "up", "over", "under",
})

STATIVE_PREPS = frozenset({
    "in", "on", "at", "near", "above", "below", "within", "outside",
    "inside", "beside", "behind",
})


@dataclass
class WordFeatures:
    word: str
    pos: str = "UNK"
    number: str = "unknown"        # sg | pl | unknown
    person: int = 0                # 1 | 2 | 3 | 0 (unknown)
    verb_form: str = "unknown"     # base | past | participle | gerund | third_sg | unknown
    countability: str = "unknown"  # count | mass | unknown
    animacy: str = "unknown"       # animate | inanimate | abstract | unknown


def _looks_plural(word: str) -> bool:
    """Surface heuristic for plural noun forms."""
    if len(word) < 4:
        return False
    if word.endswith("ss") or word.endswith("us") or word.endswith("is"):
        return False
    if word.endswith("ies"):
        return True   # cities, parties
    return word.endswith("s")


def _looks_past(word: str) -> bool:
    return word.endswith("ed") and len(word) > 3


def _looks_gerund(word: str) -> bool:
    return word.endswith("ing") and len(word) > 4


def _looks_third_sg(word: str) -> bool:
    return word.endswith("s") and len(word) > 3 and not word.endswith("ss")


def infer_word_features(word: str, pos: str) -> WordFeatures:
    """Best-effort feature inference from the word + heuristic POS tag."""
    wl = word.lower()
    f = WordFeatures(word=wl, pos=pos)

    if pos == "NOUN":
        f.person = 3
        if wl in MASS_NOUNS:
            f.countability = "mass"
            f.number = "sg"
        else:
            f.countability = "count"
            f.number = "pl" if _looks_plural(wl) else "sg"
        if wl in ANIMATE_NOUNS:
            f.animacy = "animate"
        elif wl in COMMON_NOUNS:
            f.animacy = "inanimate"
    elif pos == "PRON":
        f.person, f.number = _pronoun_features(wl)
        f.animacy = "animate" if wl in {"i", "you", "he", "she", "we",
                                          "they", "me", "him", "her",
                                          "us", "them"} else "unknown"
    elif pos == "VERB":
        cats = verb_categories(wl)
        if "linking" in cats:
            f.verb_form = "linking"
        elif _looks_past(wl):
            f.verb_form = "past"  # could be participle; we conflate
        elif _looks_gerund(wl):
            f.verb_form = "gerund"
        elif wl in COMMON_VERBS or wl in VERBS_TRANSITIVE:
            f.verb_form = "base"
        elif _looks_third_sg(wl):
            f.verb_form = "third_sg"
        else:
            f.verb_form = "base"  # default: assume base form
    elif pos == "AUX":
        # Mark for downstream prep-friendliness checks.
        if wl in PROGRESSIVE_AUX:
            f.verb_form = "linking"
        elif wl in DO_SUPPORT_AUX:
            f.verb_form = "do_support"
        elif wl in MODAL_AUX:
            f.verb_form = "modal"
        elif wl in PERFECT_AUX:
            f.verb_form = "perfect"
    elif pos == "ART":
        # Track whether the article tolerates plural ("the") or only
        # singular ("a/an").
        if wl in ("the", "this", "that", "some", "any", "every", "no",
                   "all"):
            f.number = "any"
        elif wl in ("a", "an", "another"):
            f.number = "sg"
        elif wl in ("these", "those"):
            f.number = "pl"
        else:
            f.number = "any"
    return f


_PRONOUN_INFO = {
    "i":   (1, "sg"), "we":  (1, "pl"),
    "you": (2, "any"),
    "he":  (3, "sg"), "she": (3, "sg"), "it": (3, "sg"),
    "they": (3, "pl"),
}


def _pronoun_features(word: str) -> tuple[int, str]:
    return _PRONOUN_INFO.get(word, (0, "unknown"))
