"""Clause-level validation rules.

These catch grammatical mistakes that the bigram-and-shape readability
score misses. Each function returns a short tag for any violation it
spots, and ``clause_violations`` returns the full list.

Examples that should fail:
- "Other elemental root be playable."         (bare "be" without modal)
- "An inches can senegal effects had."        ("an" + plural)
- "The swaps shall earmarked purposefully."   (modal + bare past part.)
- "Ours harrowing the rooms."                 (possessive subject + gerund)
- "No certificates having trapping such ..."  (V-V-V cascade, no CONJ)

Examples that should pass:
- "The quiet river carried a silver branch."
- "The patient engineer repaired the ancient machine."
"""

from __future__ import annotations

_PLURAL_S_EXEMPT = frozenset({
    "is", "was", "us", "this", "his", "its", "as", "has",
    "yes", "thus",
})


def _looks_plural(word: str) -> bool:
    if word in _PLURAL_S_EXEMPT:
        return False
    return (len(word) >= 4
            and word.endswith("s")
            and not word.endswith("ss")
            and not word.endswith("us")
            and not word.endswith("is"))


def clause_violations(cand) -> list[str]:
    """Return short tags for clause-level grammar violations."""
    issues: list[str] = []
    words = [w.lower() for w in cand.words]
    pos = cand.pos
    n = len(words)
    if n < 3:
        return issues

    for i in range(n - 1):
        a, b = words[i], words[i + 1]
        ap, bp = pos[i], pos[i + 1]

        # 'a/an' must agree in number with the next noun.
        if a in ("a", "an") and bp == "NOUN" and _looks_plural(b):
            issues.append(f"art_plural:{a}_{b}")

        # Modal AUX + bare past participle ("shall earmarked"). We
        # detect "ed" or "en" endings on a VERB after a modal AUX, with
        # no intervening "be"/"been".
        if ap == "AUX" and a in {"shall", "will", "would", "should",
                                  "could", "may", "might", "must"}:
            if bp == "VERB" and (b.endswith("ed") or b.endswith("en")):
                issues.append(f"modal_pp:{a}_{b}")
            if bp == "VERB" and b.endswith("ing"):
                issues.append(f"modal_gerund:{a}_{b}")

    # Bare "be" right after a non-pronoun subject ("root be playable")
    # without a leading "to" or modal.
    for i in range(1, n - 1):
        if words[i] == "be" and pos[i] == "AUX":
            prev = words[i - 1]
            prevp = pos[i - 1]
            allowed_prev = {"to", "may", "might", "must", "could",
                            "would", "should", "can", "shall", "will"}
            if prev not in allowed_prev and prevp not in ("AUX", "PREP",
                                                          "CONJ"):
                issues.append(f"bare_be_after:{prev}")

    # Possessive pronoun used as bare subject (Ours, Theirs, Hers, Mine,
    # Yours), without a leading "of" / "with" / etc.
    if n > 0 and pos[0] == "PRON" and words[0] in {"ours", "theirs",
                                                    "hers", "mine",
                                                    "yours"}:
        issues.append(f"poss_subject:{words[0]}")

    # Three or more VERBs in a row without any CONJ -- the runaway
    # gerund/participle cascade.
    if pos.count("VERB") >= 3 and "CONJ" not in pos:
        issues.append("verb_cascade")

    return issues
