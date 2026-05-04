"""Centralized candidate pipeline.

Both the multiprocessing runtime (``runtime.py``) and the native runner
(``native_runner.py``) used to maintain bespoke copies of the scoring
loop and the save gates. They drifted: e.g. one would call
``annotate_source_purity`` and the other wouldn't, or one would skip a
new gate. This module pulls the logic into one place so changes land
once and behave identically across engines.

Two entry points:
- ``score_candidate(cand, cfg, pool, syllables)``: fills every score and
  metric on the candidate in place.
- ``passes_save_gates(cand, cfg)``: returns ``(ok, reasons)``. ``ok`` is
  False if any gate rejected the candidate; ``reasons`` is the list of
  strings naming the gates that fired (empty when ok=True). Useful for
  reporting and tests.
"""

from __future__ import annotations

from .config import Config
from .scoring import (
    CoherenceScorer,
    GrammarScorer,
    ImageabilityScorer,
    NoveltyScorer,
    ReadabilityScorer,
    SemanticScorer,
    SentenceCandidate,
    annotate_source_purity,
    compute_final_score,
    compute_interest,
    compute_lexical_metrics,
)


def score_candidate(cand: SentenceCandidate,
                    cfg: Config,
                    pool,
                    syllables: dict[str, int] | None,
                    ngram_model=None) -> SentenceCandidate:
    """Run every scorer and metric helper on ``cand`` in-place.

    Returns the same candidate. Caller decides whether to ship it
    through ``passes_save_gates``.
    """
    cand.score = GrammarScorer.score(cand)
    cand.read_score = ReadabilityScorer.score(cand)
    cand.coherence_score = CoherenceScorer.score(cand)
    cand.novelty_score = NoveltyScorer.score(cand, pool.counts)
    cand.semantic_score = SemanticScorer.score(cand)
    cand.imageability_score = ImageabilityScorer.score(cand)
    # Phase 10A/B: collocation + semantic-role scorers.
    from .collocation import CollocationScorer
    from .semantic_roles import SemanticRoleScorer
    cand.collocation_score = CollocationScorer.score(cand, ngram_model)
    cand.semantic_role_score = SemanticRoleScorer.score(
        cand, metaphor_mode=cfg.metaphor_mode,
    )
    annotate_source_purity(cand, pool.discovered, cfg.lexicon_mode)
    metrics = compute_lexical_metrics(cand, syllables)
    cand.fog_score = metrics["fog_score"]
    cand.avg_word_len = metrics["avg_word_len"]
    cand.avg_content_word_len = metrics["avg_content_word_len"]
    cand.long_word_count = metrics["long_word_count"]
    cand.complex_word_count = metrics["complex_word_count"]
    cand.interest_score = compute_interest(
        cand.score, cand.read_score,
        cand.coherence_score, cand.novelty_score,
        cand.semantic_score, cand.imageability_score,
    )
    cand.final_score = compute_final_score(cand)
    cand.classification = GrammarScorer.classify(cand.score)
    cand.rendered = GrammarScorer.render(cand.words)
    return cand


def passes_save_gates(cand: SentenceCandidate,
                      cfg: Config) -> tuple[bool, list[str]]:
    """Apply every save gate. Returns (ok, rejection_reasons).

    Reasons are short strings naming the failing gate. Empty list when
    every gate passed.
    """
    reasons: list[str] = []

    if cand.score < cfg.save_threshold:
        reasons.append(f"grammar<{cfg.save_threshold}")
    if cand.read_score < cfg.readability_threshold:
        reasons.append(f"readability<{cfg.readability_threshold}")
    if cand.coherence_score < cfg.min_coherence:
        reasons.append(f"coherence<{cfg.min_coherence}")
    if cand.semantic_score < cfg.min_semantic:
        reasons.append(f"semantic<{cfg.min_semantic}")
    if cand.imageability_score < cfg.min_imageability:
        reasons.append(f"imageability<{cfg.min_imageability}")
    if cand.interest_score < cfg.min_interest:
        reasons.append(f"interest<{cfg.min_interest}")
    if not (cfg.min_fog <= cand.fog_score <= cfg.max_fog):
        reasons.append(f"fog!=[{cfg.min_fog}, {cfg.max_fog}]")
    if cand.avg_word_len < cfg.min_avg_word_len:
        reasons.append(f"avg_word_len<{cfg.min_avg_word_len}")
    if cand.avg_content_word_len < cfg.min_avg_content_word_len:
        reasons.append(f"avg_content_word_len<{cfg.min_avg_content_word_len}")
    if cand.long_word_count < cfg.min_long_words:
        reasons.append(f"long_words<{cfg.min_long_words}")
    if cand.complex_word_count < cfg.min_complex_words:
        reasons.append(f"complex_words<{cfg.min_complex_words}")
    if cand.discovered_ratio < cfg.min_discovered_ratio:
        reasons.append(f"discovered_ratio<{cfg.min_discovered_ratio}")
    if cand.discovered_content_word_count < cfg.min_discovered_content_words:
        reasons.append(
            f"discovered_content<{cfg.min_discovered_content_words}"
        )
    # Phase 10A/B gates.
    if cand.collocation_score < cfg.min_collocation:
        reasons.append(f"collocation<{cfg.min_collocation}")
    if cand.semantic_role_score < cfg.min_semantic_roles:
        reasons.append(f"semantic_roles<{cfg.min_semantic_roles}")
    if cfg.reject_unknown_pos and "UNK" in cand.pos:
        reasons.append("unknown_pos")
    if cfg.require_real_clause:
        from .clause import clause_violations  # lazy: optional rule set
        violations = clause_violations(cand)
        if violations:
            reasons.append("clause:" + ",".join(violations))
    if cfg.require_phrase_validity:
        from .phrase_validator import phrase_violations
        pv = phrase_violations(cand, cfg.phrase_strictness)
        if pv:
            reasons.append("phrase:" + ",".join(pv))

    return (len(reasons) == 0, reasons)
