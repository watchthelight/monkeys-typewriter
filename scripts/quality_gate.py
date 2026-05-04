"""Phase 10G: quality regression gate.

Reads a monkey_sentences.jsonl, runs ``scripts/eval_quality.evaluate``,
then exits 0 / 1 depending on whether the configured thresholds were met.
Suitable for CI on a tiny fixture or for detecting drift in your own
generated runs.

Usage:
    python scripts/quality_gate.py path/to/monkey_sentences.jsonl \
        --max-phrase-violation-rate 0.02 \
        --min-avg-collocation 60 \
        --min-avg-semantic-role 60 \
        --min-avg-final 70

Exit codes:
    0  every threshold passed
    1  at least one threshold failed; reasons go to stderr
    2  could not load the file
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_eval(path: Path, top: int = 10) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.eval_quality import evaluate  # type: ignore
    return evaluate(path, top=top)


def _check(summary: dict[str, Any], args) -> tuple[bool, list[str]]:
    fails: list[str] = []

    if args.max_phrase_violation_rate is not None:
        v = summary.get("phrase_violation_rate", 0.0)
        if v > args.max_phrase_violation_rate:
            fails.append(
                f"phrase_violation_rate {v:.3f} > "
                f"max {args.max_phrase_violation_rate:.3f}"
            )

    def _avg_check(key, threshold, op_name):
        if threshold is None:
            return
        # eval_quality emits avg_collocation only if collocation_score
        # is in records; fall back to a manual pass below.
        v = summary.get(key)
        if v is None:
            return
        if v < threshold:
            fails.append(f"{key} {v:.1f} < {op_name} {threshold:.1f}")

    _avg_check("avg_grammar", args.min_avg_grammar, "min_avg_grammar")
    _avg_check("avg_readability", args.min_avg_readability, "min_avg_readability")
    _avg_check("avg_interest", args.min_avg_interest, "min_avg_interest")

    # The collocation/semantic-role/final fields aren't in the legacy
    # eval. Compute from the raw records when present.
    if (args.min_avg_collocation is not None
            or args.min_avg_semantic_role is not None
            or args.min_avg_final is not None):
        try:
            with Path(args.path).open("r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        except Exception:
            rows = []
        if rows:
            def _avg(key):
                vals = [r[key] for r in rows
                        if isinstance(r.get(key), (int, float))]
                return sum(vals) / len(vals) if vals else 0.0
            if args.min_avg_collocation is not None:
                avg = _avg("collocation_score")
                if avg < args.min_avg_collocation:
                    fails.append(
                        f"avg_collocation {avg:.1f} < "
                        f"{args.min_avg_collocation:.1f}"
                    )
            if args.min_avg_semantic_role is not None:
                avg = _avg("semantic_role_score")
                if avg < args.min_avg_semantic_role:
                    fails.append(
                        f"avg_semantic_role {avg:.1f} < "
                        f"{args.min_avg_semantic_role:.1f}"
                    )
            if args.min_avg_final is not None:
                avg = _avg("final_score")
                if avg < args.min_avg_final:
                    fails.append(
                        f"avg_final {avg:.1f} < {args.min_avg_final:.1f}"
                    )

    if args.min_saved is not None and summary["records"] < args.min_saved:
        fails.append(
            f"saved {summary['records']} < min {args.min_saved}"
        )
    if args.max_saved is not None and summary["records"] > args.max_saved:
        fails.append(
            f"saved {summary['records']} > max {args.max_saved}"
        )

    return (len(fails) == 0, fails)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="path to monkey_sentences.jsonl")
    p.add_argument("--max-phrase-violation-rate", type=float, default=None)
    p.add_argument("--min-avg-grammar", type=float, default=None)
    p.add_argument("--min-avg-readability", type=float, default=None)
    p.add_argument("--min-avg-interest", type=float, default=None)
    p.add_argument("--min-avg-collocation", type=float, default=None)
    p.add_argument("--min-avg-semantic-role", type=float, default=None)
    p.add_argument("--min-avg-final", type=float, default=None)
    p.add_argument("--min-saved", type=int, default=None)
    p.add_argument("--max-saved", type=int, default=None)
    args = p.parse_args()

    path = Path(args.path)
    if not path.is_file():
        print(f"file not found: {path}", file=sys.stderr)
        return 2

    summary = _load_eval(path)
    if summary.get("records", 0) == 0:
        # No saves at all is a kind of failure when we asked for any.
        if args.min_saved and args.min_saved > 0:
            print("no saved sentences to evaluate", file=sys.stderr)
            return 1
        print("no saved sentences (nothing to gate)")
        return 0

    ok, fails = _check(summary, args)
    if ok:
        print(f"quality gate: PASS ({summary['records']} records)")
        return 0
    print(f"quality gate: FAIL ({len(fails)} criteria)", file=sys.stderr)
    for f in fails:
        print(f"  - {f}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
