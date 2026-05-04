"""Phase 9G: final_score blend + eval_quality harness."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from monkeys.scoring import SentenceCandidate, compute_final_score


def _filled_cand(**overrides):
    base = dict(
        words=["the", "cat", "ran"],
        pos=["ART", "NOUN", "VERB"],
        template_name="t",
        score=80, read_score=80,
        coherence_score=80, novelty_score=50,
        semantic_score=70, imageability_score=70,
        interest_score=75,
        fog_score=8.0, avg_word_len=4.0, avg_content_word_len=4.5,
        long_word_count=1, complex_word_count=0,
        source_mode="discovered",
        discovered_word_count=3, seeded_word_count=0,
        discovered_content_word_count=2, seeded_content_word_count=0,
        discovered_ratio=1.0,
    )
    base.update(overrides)
    return SentenceCandidate(**base)


def test_final_score_within_bounds():
    c = _filled_cand()
    score = compute_final_score(c)
    assert 0 <= score <= 100


def test_final_score_penalises_unknown_pos():
    a = _filled_cand()
    b = _filled_cand(pos=["ART", "UNK", "VERB"])
    assert compute_final_score(a) > compute_final_score(b)


def test_final_score_penalises_low_discovered_ratio_in_assisted():
    a = _filled_cand(source_mode="assisted", discovered_ratio=0.50,
                     discovered_word_count=2)
    b = _filled_cand(source_mode="assisted", discovered_ratio=0.10,
                     discovered_word_count=1, seeded_word_count=2)
    assert compute_final_score(a) > compute_final_score(b)


def test_final_score_rewards_complexity():
    plain = _filled_cand(long_word_count=0, complex_word_count=0)
    rich = _filled_cand(long_word_count=2, complex_word_count=2)
    assert compute_final_score(rich) >= compute_final_score(plain)


def test_eval_quality_script_runs(tmp_path):
    """Tiny fixture: write a 3-record JSONL, run scripts/eval_quality.py
    in --json mode, check it returns sensible keys."""
    fix = tmp_path / "fx.jsonl"
    rows = [
        {
            "sentence": "The dog ran.", "grammar_score": 88,
            "readability_score": 80, "coherence_score": 90,
            "novelty_score": 50, "semantic_score": 70,
            "imageability_score": 60, "interest_score": 75,
            "fog_score": 4.5, "avg_word_len": 3.5,
            "avg_content_word_len": 4.0,
            "long_word_count": 0, "complex_word_count": 0,
            "discovered_ratio": 1.0,
            "words": ["the", "dog", "ran"],
            "pos": ["ART", "NOUN", "VERB"],
        },
        {
            "sentence": "An inches fell.", "grammar_score": 70,
            "readability_score": 70, "coherence_score": 70,
            "novelty_score": 50, "semantic_score": 50,
            "imageability_score": 50, "interest_score": 65,
            "fog_score": 6.0, "avg_word_len": 5.0,
            "avg_content_word_len": 6.0,
            "long_word_count": 1, "complex_word_count": 0,
            "discovered_ratio": 0.5,
            # an + plural noun -- phrase_violations should fire.
            "words": ["an", "inches", "fell"],
            "pos": ["ART", "NOUN", "VERB"],
        },
    ]
    with fix.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    repo = Path(__file__).resolve().parent.parent
    res = subprocess.run(
        [sys.executable, "scripts/eval_quality.py", str(fix), "--json"],
        cwd=str(repo), capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stderr
    summary = json.loads(res.stdout)
    assert summary["records"] == 2
    assert summary["phrase_violation_rate"] > 0  # the inches case fires
    assert summary["article_plural_mismatch"] >= 1
