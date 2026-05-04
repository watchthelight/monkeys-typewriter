"""Monkeys on Typewriters package.

Entry point: ``python -m monkeys`` or ``python monkeys.py``.

Public objects re-exported here are stable across patch versions; deeper
imports are not.
"""

from .config import Config
from .scoring import GrammarScorer, ReadabilityScorer, SentenceCandidate

__version__ = "0.4.0"

__all__ = [
    "Config",
    "GrammarScorer",
    "ReadabilityScorer",
    "SentenceCandidate",
    "__version__",
]
