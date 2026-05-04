# Monkeys on Typewriters

A chaotic terminal experiment. Pegs every CPU core generating uniform
random characters, fishes real English words out of the noise, assembles
sentences from the surviving words, scores them against transparent
grammar / readability / coherence / novelty rubrics, and bundles the
survivors into chapters written to disk as Markdown.

## Install

```bash
git clone git@github.com:watchthelight/monkeys-typewriter.git
cd monkeys-typewriter
pip install -e ".[ui,mem,real]"   # rich UI + RSS + real dictionaries
```

Optional extras:

- `[ui]`   -- [rich](https://github.com/Textualize/rich) live dashboard.
- `[mem]`  -- `psutil` so the final report shows RSS.
- `[real]` -- `wordfreq` + `cmudict` for the dictionary profiles described
              below. Without it only the embedded fallback profile works.
- `[dev]`  -- pytest + ruff + pyright.

### Native (Rust) engine -- 24-core path

The native engine wraps a Rust extension that runs the generation +
tokenisation hot loop across a Rayon thread pool with the GIL released.
Build it once after cloning:

```bash
pip install maturin
cd native
maturin build --release
pip install --force-reinstall target/wheels/monkeys_native-*.whl
cd ..
python -m monkeys --engine native --threads 24 --benchmark --seconds 5
```

Native is opt-in. Without the extension installed, ``--engine native``
falls back to ``bytes`` and prints a note in the banner.

## Run

```bash
python monkeys.py                       # script entrypoint
python -m monkeys                       # module entrypoint
monkeys                                 # console script (after install)

monkeys --workers 16 --batch-size 200000 --space-prob 0.16
monkeys --dictionary /usr/share/dict/words --save-threshold 75
monkeys --benchmark --seconds 10
monkeys --run-dir runs --seed 42
monkeys --sentence-mode hybrid --chapter-mode bucket
```

Stop with `Ctrl+C` (or `Ctrl+Break` on Windows). Workers shut down
cleanly and a final summary prints.

## What it does

1. **Generate**: each worker process emits batches of random `[a-z]+space`
   characters via the configured engine (`bytes` by default;
   `bytes-split` and `choices` available).
2. **Tokenise**: the worker scans for whitespace-separated runs that
   match the loaded dictionary. With `--boundary-mode carry` (default),
   tokens that straddle a batch boundary are preserved across batches.
3. **Pool**: the main process aggregates valid words into a frequency
   pool partitioned by POS, with cached samplers for fast sentence
   construction.
4. **Build**: each tick, the sentence builder produces candidates via
   one of four strategies -- POS templates, mini NP/VP/PP grammar,
   phrase Markov, random ordering -- or in stream/hybrid modes draws
   from arrival-order word windows.
5. **Score**: every candidate gets five scores (grammar, readability,
   coherence, novelty, interest). Survivors clear configurable
   `--save-threshold` (grammar) and `--readability-threshold` gates.
6. **Chapter**: saved sentences are accumulated into chapters and
   written to `chapters.md` (prose) and `chapters.jsonl` (structured).

## Scoring rubrics

All five scores are 0..100 and rule-based; nothing is opaque.

- **grammar** (`GrammarScorer`) -- structural shape: subject/verb
  presence, subject before verb, article + noun phrasing, preposition
  + noun phrasing, sane length, no impossible POS adjacents.
- **readability** (`ReadabilityScorer`) -- whether it actually reads:
  bigram quality table, pronoun-aux agreement (rejects `i are`),
  object/possessive pronoun rules, content-word repetition penalty,
  unknown-token density.
- **coherence** (`CoherenceScorer`) -- bigram-quality density combined
  with the unique-word ratio.
- **novelty** (`NoveltyScorer`) -- inverse pool sqrt-frequency. Rare
  words score higher.
- **interest** (`compute_interest`) -- weighted blend that floors hard
  when grammar or readability is low, so unreadable garbage cannot
  ride novelty alone.

A sentence is saved only when both `--save-threshold` (grammar) and
`--readability-threshold` clear.

## Engines

| engine        | path                                              | typical chars/s* |
|---------------|---------------------------------------------------|-----------------:|
| `choices`     | `random.Random.choices` over a Python str list    |    ~46 M          |
| `bytes-split` | `bytes.translate` then `decode + str.split`       |   ~240 M          |
| `bytes`       | `bytes.translate` + `bytes.split` + lazy decode   |   ~259 M          |
| `native`  (1) | Rust + Rayon, GIL released, hashbrown HashSet     |   ~285 M          |
| `native`  (4) | "                                                 |  ~1.10 GB         |
| `native` (12) | "                                                 |  ~2.65 GB         |
| `native` (24) | "                                                 |  ~4.08 GB         |

*4-second benches, seed 42, 100k batch (200k for native), 24-core CPU.
The native row scales with `--threads`.

`bytes` is the default. `bytes-split` is kept as an explicit choice so
you can compare without code changes:

```bash
for E in choices bytes-split bytes; do
  monkeys --engine "$E" --benchmark --seconds 5 --quiet --seed 42
done
for T in 1 4 12 24; do
  monkeys --engine native --threads "$T" --batch-size 200000 \
    --benchmark --seconds 5 --quiet --seed 42
done
```

`bytes` and `bytes-split` require an ASCII alphabet. With non-ASCII
they auto-fall back to `choices`; the banner and final report print
the actually-selected engine. `native` falls back to `bytes` when the
Rust extension is not installed.

## Dictionary profiles

`--dictionary-profile <name>` selects the source of the lexicon:

| profile     | source                                       | typical size |
|-------------|----------------------------------------------|-------------:|
| `fallback`  | embedded ~3000-word list (no extras needed)  |       ~3000  |
| `common`    | wordfreq, zipf >= 4.0                        |       ~7000  |
| `balanced`  | wordfreq, zipf >= 3.0                        |      ~28000  |
| `literary`  | wordfreq, zipf >= 2.0, length up to 24       |      ~80000  |
| `strict`    | zipf >= 4.0 AND present in cmudict           |       ~7000  |

`common`/`balanced`/`literary`/`strict` require `pip install
'.[real]'` (which pulls in wordfreq + cmudict). Lexicons are pickled
to `.monkeys_cache/` after the first build; subsequent runs reload in
milliseconds.

## Lexicon modes

`--lexicon-mode <name>` controls how the sentence builder draws on the
lexicon:

- `discovered` (default) -- pure simulation. The sentence builder only
  ever sees words the workers actually generated from random text.
  Pure "monkeys at typewriters" purity.
- `assisted` -- pre-seed the pool with the full lexicon at frequency 1.
  Workers continue to discover words; their hits add to the existing
  frequencies. Output looks more like English faster.
- `curated` -- pool is the lexicon (with extra weight). Workers run and
  count chars but their valid-word stream barely matters; sentences
  draw from the dictionary. Highest-quality prose, lowest "I generated
  this from random noise" purity.

Honest note: `discovered` is the experiment in its purest form.
`assisted` and `curated` give you Borges-flavoured nonsense in
recognisable English much sooner.

## Long-word + readability gates

```
--min-content-word-len N      # minimum length to use as a content word
--preferred-content-word-len N  # bias kicks in above this length
--long-word-bias FLOAT        # 0 disables; 0.3 strongly favours longer
--min-fog FLOAT --max-fog FLOAT
```

`--long-word-bias` weights content-word sampling by `(1 + bias *
max(0, len - preferred))`. Function words (the/a/of/and/...) ignore the
bias entirely; pumping it up just makes nouns and verbs prefer longer
forms. `--min-fog`/`--max-fog` gate saved sentences by their Gunning
Fog score (computed from cmudict syllables when available, else a
vowel-group heuristic).

## Sentence modes

- `--sentence-mode pool` (default): the builder draws words from the
  POS-partitioned pool. Cleaner output; no surprise word combinations
  that the templates wouldn't allow.
- `--sentence-mode stream`: scores fixed-size windows of valid words
  in the order they were discovered. Often word-salad-shaped, but it
  occasionally surfaces sentences the recombination strategies would
  never assemble.
- `--sentence-mode hybrid`: 70% pool / 30% stream.

Honest note: `pool` produces the highest save count per second.
`stream` and `hybrid` produce *different* output, not better output.
Pick based on whether you want clean structure or controlled
weirdness.

## Outputs

- `monkey_sentences.txt` -- one saved sentence per line, prefixed with
  `[g<grammar> r<readability> c<coherence> n<novelty> i<interest>]`.
- `monkey_sentences.jsonl` -- one JSON object per saved sentence with
  every score, the POS sequence, the build template, runtime metadata.
- `chapters.md` -- titled chapters of saved sentences as prose.
- `chapters.jsonl` -- structured chapter records with avg scores.

`--append` keeps existing files; default is to truncate. `--run-dir
<path>` rebases all four outputs into a timestamped subdirectory
(`<path>/run-YYYYMMDDTHHMMSS/...`) so each run is isolated.

## Architecture

The `monkeys/` package is split for clarity:

| Module                 | Role                                                |
|------------------------|-----------------------------------------------------|
| `config.py`            | `Config` dataclass, validation, effective_engine    |
| `seeding.py`           | blake2b-namespaced deterministic seed derivation    |
| `stats.py`             | `WorkerStats`, `GlobalStats`, `RateMeter`           |
| `dictionary.py`        | `DictionaryLoader` + embedded fallback (~3000 words)|
| `pos.py`               | POS lexicons, templates, phrase pairs, `POSGuesser` |
| `word_pool.py`         | `WordPool` with cached per-POS samplers + eviction  |
| `scoring.py`           | `SentenceCandidate`, all scorers, render            |
| `sentence_builder.py`  | template / grammar / phrase / random / stream       |
| `workers.py`           | engines, byte/str scanners, `worker_proc`           |
| `output.py`            | `DedupCache`, `ResultSaver`, `ChapterAccumulator`   |
| `dashboard.py`         | rich panels + plain-text fallback + RSS lookup      |
| `runtime.py`           | `run` orchestrator (mp path) + final report         |
| `native_runner.py`     | single-process Rayon path -- only when native built |
| `lexicon.py`           | wordfreq/cmudict-driven dictionary profiles + cache |
| `seeding.py`           | blake2b-namespaced deterministic seed derivation    |
| `__main__.py`          | argparse + entrypoint                               |
| `native/`              | Rust crate (PyO3 + Rayon); built via maturin        |

`monkeys.py` at the project root is a thin shim over `monkeys.__main__`;
it exists only so `python monkeys.py` keeps working.

## Better dictionaries

```bash
monkeys --dictionary /usr/share/dict/words      # Linux, macOS
monkeys --dictionary /usr/dict/words            # older Unix
monkeys --dictionary words.txt                  # any newline list
```

The embedded fallback is curated for short common words (1-5 letters)
because uniform random text only realistically stumbles on those.

## Limits

- POS tagger is heuristic. It's wrong sometimes, deliberately.
- Scoring is rule-based and shallow; it catches many sins (repeats,
  agreement, bad bigrams) but cannot judge semantics. Expect surreal
  but grammatically-clean output.
- Random text is uniform-ish over [a-z + space]; the chance of
  stumbling on a long word falls off exponentially. Most discoveries
  are 2-4 chars.
- The `bytes` engine quantises per-character probability to 1/256
  buckets, so per-letter probability varies by up to ~0.4 pp from the
  uniform target. Imperceptible at the simulator level.

## Development

```bash
pip install -e ".[dev,ui,mem]"
pytest                     # 106 tests
ruff check monkeys tests
pyright
```

CI (GitHub Actions) runs ruff + pytest across Python 3.9-3.13 plus a
1-second benchmark smoke on every push and PR; pyright runs on a
separate job pinned to 3.12.
