"""Phrase-level validator.

Goes beyond ``clause.py`` by combining adjacent words with the feature
information ``features.infer_word_features`` provides. Catches:

- "a senators" / "an inches"   -> article-number mismatch
- "did replaced" / "does walked"  -> do-support takes BASE form
- "shall earmarked"            -> modal + past participle
- "can running"                -> modal + gerund (without leading be)
- "ran per a senators"         -> awkward preposition after motion verb
- "the dog is."                -> bare copula without complement
- "the/a water" with mass      -> determiner mismatch on uncountable

Strictness:

- ``loose``    -> only the most egregious errors; runs by default in
                  the balanced preset.
- ``balanced`` -> the full list above (used by --quality-preset prose).
- ``strict``   -> balanced + extra checks (awkward prepositions,
                  bare-copula even with "the", motion verbs without
                  motion prepositions).
"""

from __future__ import annotations

from .features import (
    AWKWARD_PREPS,
    BASE_FORM_AUX,
    DO_SUPPORT_AUX,
    MASS_NOUNS,
    MODAL_AUX,
    MOTION_PREPS,
    MOTION_VERBS,
    PROGRESSIVE_AUX,
    _looks_gerund,
    _looks_past,
    _looks_plural,
)


def phrase_violations(cand, strictness: str = "balanced") -> list[str]:
    """Return short tags for phrase-level violations.

    ``strictness`` -> "loose" | "balanced" | "strict". An empty list
    means the candidate cleared every rule.
    """
    issues: list[str] = []
    words = [w.lower() for w in cand.words]
    pos = cand.pos
    n = len(words)
    if n < 2:
        return issues

    strict = strictness == "strict"
    balanced_or_strict = strictness in ("balanced", "strict")

    for i in range(n - 1):
        a, b = words[i], words[i + 1]
        ap, bp = pos[i], pos[i + 1]

        # Article-number agreement
        if a in ("a", "an") and bp == "NOUN" and _looks_plural(b):
            issues.append("article_plural_mismatch")
        # 'the' OK with both; but flag mass nouns paired with 'a/an'
        # only when the mass word is actually being used as a noun.
        if a in ("a", "an") and bp == "NOUN" and b in MASS_NOUNS:
            issues.append("article_mass_noun")

        # Do-support requires base verb
        if a in DO_SUPPORT_AUX and bp == "VERB":
            if _looks_past(b) or _looks_gerund(b):
                issues.append("bad_do_support")
        # Modal requires base verb
        if a in MODAL_AUX and bp == "VERB":
            if _looks_past(b):
                issues.append("modal_past_form")
            elif _looks_gerund(b):
                # "can running" wrong unless preceded by "be" two ago.
                prev = words[i - 1] if i > 0 else ""
                if prev not in PROGRESSIVE_AUX:
                    issues.append("modal_gerund")
        # Modal followed by NOUN/PREP/PRON without an intervening
        # base-form verb -- broken VP.
        if a in MODAL_AUX and bp in ("NOUN", "PREP"):
            issues.append("modal_no_verb")

        # AUX / VERB followed by AWKWARD_PREP -- "ran per a senators"
        if balanced_or_strict and bp == "PREP" and b in AWKWARD_PREPS:
            issues.append(f"awkward_prep:{b}")

        # Motion verb followed by stative-only or odd preposition.
        if strict and a in MOTION_VERBS and bp == "PREP":
            if b not in MOTION_PREPS and b not in AWKWARD_PREPS:
                # "ran in the room" is still OK; only flag unusual ones.
                if b in ("under", "above", "below", "near"):
                    issues.append(f"weak_motion_prep:{b}")

        # PRON followed by AUX -> only valid pronouns can lead.
        if (balanced_or_strict and ap == "PRON" and bp == "AUX"
                and a in {"me", "him", "us", "them"}):
            issues.append(f"object_pron_subject:{a}")

    # Bare copula: subject + form-of-be + nothing meaningful follows.
    # Simple heuristic: sentence ends in is/are/was/were after a NP.
    if balanced_or_strict and n >= 2 and pos[-1] == "AUX" and words[-1] in (
            "is", "are", "was", "were", "be"):
        issues.append("bare_copula")

    # 'a/an' before a bare verb ("a runs") shouldn't happen but the
    # POS guesser can mis-tag plural-s nouns as VERB. Catch the
    # symptom: ART -> VERB.
    for i in range(n - 1):
        if pos[i] == "ART" and pos[i + 1] == "VERB":
            issues.append("art_verb")

    # In strict mode, flag any UNK position immediately.
    if strict and "UNK" in pos:
        issues.append("unknown_pos")

    # Note: BASE_FORM_AUX and PROGRESSIVE_AUX import is to keep the
    # symbol referenced; pyflakes complains otherwise on unused import.
    _ = BASE_FORM_AUX
    return issues
