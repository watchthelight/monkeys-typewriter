#!/usr/bin/env python3
"""
Monkeys on Typewriters
======================

A chaotic terminal experiment: pegs every CPU core generating uniform
random characters, fishes real English words out of the noise, assembles
sentences from the surviving words, scores them against transparent
grammar + readability rubrics, and bundles the survivors into chapters
written to disk as Markdown.

Backward-compatible entrypoint
------------------------------
This file is a thin shim. The real code lives in the ``monkeys/``
package alongside it. Both of these run the same program:

    python monkeys.py
    python -m monkeys

Quickstart
----------
    pip install rich            # optional but pretty
    python monkeys.py
    python monkeys.py --workers 16 --batch-size 200000 --space-prob 0.16
    python monkeys.py --dictionary /usr/share/dict/words --save-threshold 75
    python monkeys.py --benchmark --seconds 10
    python monkeys.py --run-dir runs --seed 42

See ``monkeys/`` for module-level docs:
- ``config.py``           - Config dataclass
- ``stats.py``            - WorkerStats, GlobalStats, RateMeter
- ``dictionary.py``       - DictionaryLoader + embedded fallback
- ``pos.py``              - POSGuesser, lexicons, templates
- ``word_pool.py``        - WordPool with cached per-POS samplers
- ``scoring.py``          - SentenceCandidate, GrammarScorer, ReadabilityScorer
- ``sentence_builder.py`` - SentenceBuilder (template/phrase/random)
- ``workers.py``          - ChoicesEngine, BytesEngine, worker_proc
- ``output.py``           - DedupCache, ResultSaver, ChapterAccumulator
- ``dashboard.py``        - Live rich dashboard + plain-text fallback
- ``runtime.py``          - run() orchestrator + final report
- ``__main__.py``         - argparse + entrypoint
"""

from __future__ import annotations

import multiprocessing as mp
import sys

from monkeys.__main__ import main


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
