"""Phase 9F: quality evaluation harness.

Reads a monkey_sentences.jsonl produced by a run and prints summary
metrics: averages, phrase-violation rate, source-purity, top samples
by interest.

Usage:
    python scripts/eval_quality.py path/to/monkey_sentences.jsonl
    python scripts/eval_quality.py path/to/monkey_sentences.jsonl --top 20

Imports the local monkeys package; run from the repo root.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _load_records(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _safe_avg(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return statistics.fmean(vals) if vals else 0.0


def evaluate(path: Path, top: int = 10) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from monkeys.phrase_validator import phrase_violations  # type: ignore
    from monkeys.scoring import SentenceCandidate  # type: ignore

    rows = _load_records(path)
    n = len(rows)
    if n == 0:
        return {"records": 0}

    summary: dict[str, Any] = {
        "records": n,
        "avg_grammar":     _safe_avg(rows, "grammar_score"),
        "avg_readability": _safe_avg(rows, "readability_score"),
        "avg_coherence":   _safe_avg(rows, "coherence_score"),
        "avg_semantic":    _safe_avg(rows, "semantic_score"),
        "avg_imageability": _safe_avg(rows, "imageability_score"),
        "avg_interest":    _safe_avg(rows, "interest_score"),
        "avg_fog":         _safe_avg(rows, "fog_score"),
        "avg_avg_word_len": _safe_avg(rows, "avg_word_len"),
        "avg_avg_content_word_len": _safe_avg(rows, "avg_content_word_len"),
        "avg_discovered_ratio": _safe_avg(rows, "discovered_ratio"),
        "avg_long_words":   _safe_avg(rows, "long_word_count"),
        "avg_complex_words": _safe_avg(rows, "complex_word_count"),
    }

    # Phrase violations applied post-hoc to every saved record.
    phrase_total = 0
    phrase_buckets: dict[str, int] = {}
    art_plural = 0
    bad_dosup = 0
    awk_prep = 0
    bare_cop = 0
    unk_pos = 0
    for r in rows:
        words = r.get("words") or []
        pos = r.get("pos") or []
        if not words or not pos or len(words) != len(pos):
            continue
        cand = SentenceCandidate(words=words, pos=pos, template_name="x")
        viol = phrase_violations(cand, "balanced")
        if viol:
            phrase_total += 1
            for v in viol:
                key = v.split(":", 1)[0]
                phrase_buckets[key] = phrase_buckets.get(key, 0) + 1
                if key == "article_plural_mismatch":
                    art_plural += 1
                elif key == "bad_do_support":
                    bad_dosup += 1
                elif key == "awkward_prep":
                    awk_prep += 1
                elif key == "bare_copula":
                    bare_cop += 1
                elif key == "unknown_pos":
                    unk_pos += 1

    summary["phrase_violation_rate"] = phrase_total / n
    summary["phrase_violation_buckets"] = phrase_buckets
    summary["article_plural_mismatch"] = art_plural
    summary["bad_do_support"] = bad_dosup
    summary["awkward_prep"] = awk_prep
    summary["bare_copula"] = bare_cop
    summary["unknown_pos"] = unk_pos

    # Top by interest.
    top_rows = sorted(rows, key=lambda r: r.get("interest_score", 0),
                      reverse=True)[:top]
    summary["top"] = [
        {
            "interest": r.get("interest_score", 0),
            "grammar":  r.get("grammar_score", 0),
            "readability": r.get("readability_score", 0),
            "discovered_ratio": r.get("discovered_ratio", 0),
            "sentence": r.get("sentence", ""),
        }
        for r in top_rows
    ]
    return summary


def _print(summary: dict[str, Any]) -> None:
    if summary.get("records", 0) == 0:
        print("(no records)")
        return
    n = summary["records"]
    print(f"records              : {n}")
    print(f"avg grammar          : {summary['avg_grammar']:.1f}")
    print(f"avg readability      : {summary['avg_readability']:.1f}")
    print(f"avg coherence        : {summary['avg_coherence']:.1f}")
    print(f"avg semantic         : {summary['avg_semantic']:.1f}")
    print(f"avg imageability     : {summary['avg_imageability']:.1f}")
    print(f"avg interest         : {summary['avg_interest']:.1f}")
    print(f"avg fog              : {summary['avg_fog']:.2f}")
    print(f"avg word len         : {summary['avg_avg_word_len']:.2f}")
    print(f"avg content-word len : {summary['avg_avg_content_word_len']:.2f}")
    print(f"avg discovered ratio : {summary['avg_discovered_ratio']:.2%}")
    print(f"avg long words       : {summary['avg_long_words']:.2f}")
    print(f"avg complex words    : {summary['avg_complex_words']:.2f}")
    print(f"phrase violation rate: {summary['phrase_violation_rate']:.1%}")
    if summary["phrase_violation_buckets"]:
        print("  buckets:")
        for k, v in sorted(summary["phrase_violation_buckets"].items(),
                            key=lambda x: -x[1]):
            print(f"    {k:30s}: {v}")
    print()
    print(f"--- top {len(summary['top'])} by interest ---")
    for r in summary["top"]:
        print(f"  i={r['interest']:>3} g={r['grammar']:>3} "
              f"r={r['readability']:>3} src={r['discovered_ratio']:.0%}  "
              f"{r['sentence']}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="path to monkey_sentences.jsonl")
    p.add_argument("--top", type=int, default=10,
                   help="number of top-interest sentences to display")
    p.add_argument("--json", action="store_true",
                   help="emit summary as JSON instead of pretty text")
    args = p.parse_args()
    summary = evaluate(Path(args.path), top=args.top)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
