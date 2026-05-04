"""Phase 10G: quality_gate exit-code regression."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _write_fixture(path: Path, **overrides):
    """Write a tiny JSONL with one record. Pass overrides to tweak."""
    base = {
        "sentence": "The dog ran.",
        "grammar_score": 90, "readability_score": 85,
        "coherence_score": 90, "novelty_score": 50,
        "semantic_score": 70, "imageability_score": 70,
        "interest_score": 80,
        "collocation_score": 70, "semantic_role_score": 75,
        "final_score": 78,
        "fog_score": 4.5,
        "avg_word_len": 3.5, "avg_content_word_len": 4.0,
        "long_word_count": 0, "complex_word_count": 0,
        "discovered_ratio": 1.0,
        "words": ["the", "dog", "ran"],
        "pos": ["ART", "NOUN", "VERB"],
    }
    base.update(overrides)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(base) + "\n")


def _run_gate(*args):
    repo = Path(__file__).resolve().parent.parent
    return subprocess.run(
        [sys.executable, "scripts/quality_gate.py", *args],
        cwd=str(repo), capture_output=True, text=True, timeout=60,
    )


def test_gate_passes_when_thresholds_met(tmp_path):
    fix = tmp_path / "fx.jsonl"
    _write_fixture(fix)
    res = _run_gate(str(fix),
                    "--min-avg-grammar", "80",
                    "--min-avg-collocation", "60",
                    "--min-avg-semantic-role", "60",
                    "--min-avg-final", "70")
    assert res.returncode == 0, res.stderr
    assert "PASS" in res.stdout


def test_gate_fails_on_low_collocation(tmp_path):
    fix = tmp_path / "fx.jsonl"
    _write_fixture(fix, collocation_score=20)
    res = _run_gate(str(fix), "--min-avg-collocation", "60")
    assert res.returncode == 1
    assert "avg_collocation" in res.stderr


def test_gate_fails_on_low_semantic_role(tmp_path):
    fix = tmp_path / "fx.jsonl"
    _write_fixture(fix, semantic_role_score=10)
    res = _run_gate(str(fix), "--min-avg-semantic-role", "60")
    assert res.returncode == 1
    assert "avg_semantic_role" in res.stderr


def test_gate_min_saved(tmp_path):
    fix = tmp_path / "fx.jsonl"
    _write_fixture(fix)  # writes one record
    res = _run_gate(str(fix), "--min-saved", "5")
    assert res.returncode == 1
    assert "saved 1" in res.stderr


def test_gate_max_phrase_violation_rate(tmp_path):
    fix = tmp_path / "fx.jsonl"
    # Write a single record with an "an inches" pattern -> phrase rate 1.0.
    _write_fixture(fix, words=["an", "inches", "fell"],
                    pos=["ART", "NOUN", "VERB"])
    res = _run_gate(str(fix), "--max-phrase-violation-rate", "0.10")
    assert res.returncode == 1
    assert "phrase_violation_rate" in res.stderr


def test_gate_returns_2_for_missing_file(tmp_path):
    missing = tmp_path / "nope.jsonl"
    res = _run_gate(str(missing))
    assert res.returncode == 2
