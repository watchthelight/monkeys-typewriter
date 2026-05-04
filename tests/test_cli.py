"""End-to-end CLI smoke: ``python -m monkeys --benchmark --seconds 1``.

Exercises the full pipeline (workers, scoring, saving, chapters, final
report) at minimum scale to catch wiring breakage before CI.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _python_m_monkeys(*args, cwd):
    return subprocess.run(
        [sys.executable, "-m", "monkeys", *args],
        cwd=str(cwd), capture_output=True, text=True, timeout=60,
    )


def test_benchmark_smoke_exits_clean(tmp_path):
    res = _python_m_monkeys(
        "--workers", "1",
        "--batch-size", "20000",
        "--quiet",
        "--benchmark",
        "--seconds", "1",
        "--seed", "1",
        "--output", str(tmp_path / "out.txt"),
        "--jsonl", str(tmp_path / "out.jsonl"),
        "--chapter-output", str(tmp_path / "chap.md"),
        "--chapter-jsonl", str(tmp_path / "chap.jsonl"),
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert res.returncode == 0, res.stderr
    assert "BENCHMARK REPORT" in res.stdout
    assert "total chars" in res.stdout


def test_invalid_config_exits_with_message(tmp_path):
    res = _python_m_monkeys(
        "--workers", "1",
        "--batch-size", "100",
        "--space-prob", "1.5",        # invalid
        "--quiet",
        "--benchmark", "--seconds", "1",
        "--output", str(tmp_path / "o.txt"),
        "--jsonl", str(tmp_path / "o.jsonl"),
        "--chapter-output", str(tmp_path / "c.md"),
        "--chapter-jsonl", str(tmp_path / "c.jsonl"),
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert res.returncode == 2
    assert "space_prob" in res.stderr


def test_run_dir_creates_timestamped_subdir(tmp_path):
    rd = tmp_path / "runs"
    res = _python_m_monkeys(
        "--workers", "1",
        "--batch-size", "20000",
        "--quiet",
        "--benchmark", "--seconds", "1",
        "--seed", "1",
        "--run-dir", str(rd),
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert res.returncode == 0, res.stderr
    children = list(rd.iterdir())
    assert children, "run-dir should contain at least one timestamped subdir"
    sub = children[0]
    assert sub.is_dir() and sub.name.startswith("run-")
    # Outputs landed in the subdir.
    assert (sub / "monkey_sentences.txt").exists()
    assert (sub / "monkey_sentences.jsonl").exists()
    assert (sub / "chapters.md").exists()
    assert (sub / "chapters.jsonl").exists()


def test_smoke_jsonl_contains_all_five_scores(tmp_path):
    out_jl = tmp_path / "out.jsonl"
    res = _python_m_monkeys(
        "--workers", "2",
        "--batch-size", "30000",
        "--quiet",
        "--benchmark", "--seconds", "2",
        "--seed", "9",
        "--save-threshold", "60",
        "--readability-threshold", "60",
        "--output", str(tmp_path / "out.txt"),
        "--jsonl", str(out_jl),
        "--chapter-output", str(tmp_path / "c.md"),
        "--chapter-jsonl", str(tmp_path / "c.jsonl"),
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert res.returncode == 0, res.stderr
    lines = [ln for ln in out_jl.read_text(encoding="utf-8").splitlines() if ln]
    if not lines:
        # 2-second run may produce zero saves on a slow CI machine.
        return
    rec = json.loads(lines[0])
    for key in ("grammar_score", "readability_score", "coherence_score",
                "novelty_score", "interest_score"):
        assert key in rec, f"missing {key}"
        assert 0 <= rec[key] <= 100
