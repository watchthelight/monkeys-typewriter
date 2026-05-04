"""Dictionary profiles + lexicon builder.

Profiles (``--dictionary-profile``):

- ``fallback``  : embedded ~3000-word list only. No external deps.
- ``common``    : wordfreq top by zipf >= 4.0. Everyday English.
- ``balanced``  : wordfreq zipf >= 3.0, length 1..18. Default-like.
- ``literary``  : wordfreq zipf >= 2.0, length up to 24. Rarer words.
- ``strict``    : zipf >= 4.0 AND present in cmudict. Highly curated.

Lexicon modes (``--lexicon-mode``):

- ``discovered`` : workers must produce every word from random text.
                  Pool grows from the worker stream; main process never
                  pre-seeds from the lexicon. Pure simulation.
- ``assisted``   : pool is pre-seeded with the lexicon (frequency 1).
                  Workers continue to discover words; their hits boost
                  pool frequencies. Sentence builder draws from both.
- ``curated``    : pool is the lexicon, no growth. Workers don't even
                  need to scan tokens. Use this when you want clean
                  prose at the cost of "monkey at typewriter" purity.

Cache: built lexicons are pickled to ``.monkeys_cache/`` and reloaded
on subsequent runs with the same parameters. Cache is keyed by profile
+ length window + dependency availability.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .dictionary import DictionaryLoader, _build_fallback_words
from .pos import POSGuesser

VALID_PROFILES = ("fallback", "common", "balanced", "literary", "strict")
VALID_LEXICON_MODES = ("discovered", "assisted", "curated")

CACHE_VERSION = 3


# Phase 8G: words wordfreq emits in lowercase that are obvious proper
# nouns. Filter at lexicon-build time when reject_proper_nouns=True.
GEOGRAPHIC_NAMES = frozenset({
    # Countries
    "afghanistan", "albania", "algeria", "andorra", "angola", "argentina",
    "armenia", "australia", "austria", "azerbaijan", "bahrain", "bangladesh",
    "belarus", "belgium", "belize", "bhutan", "bolivia", "bosnia",
    "botswana", "brazil", "brunei", "bulgaria", "burma", "burundi",
    "cambodia", "cameroon", "canada", "chad", "chile", "china",
    "colombia", "comoros", "congo", "croatia", "cuba", "cyprus",
    "czechia", "denmark", "djibouti", "dominica", "ecuador", "egypt",
    "england", "eritrea", "estonia", "ethiopia", "fiji", "finland",
    "france", "gabon", "gambia", "georgia", "germany", "ghana",
    "greece", "guatemala", "guinea", "guyana", "haiti", "honduras",
    "hungary", "iceland", "india", "indonesia", "iran", "iraq",
    "ireland", "israel", "italy", "jamaica", "japan", "jordan",
    "kazakhstan", "kenya", "kiribati", "korea", "kosovo", "kuwait",
    "kyrgyzstan", "laos", "latvia", "lebanon", "lesotho", "liberia",
    "libya", "liechtenstein", "lithuania", "luxembourg", "macedonia",
    "madagascar", "malawi", "malaysia", "maldives", "mali", "malta",
    "mauritania", "mauritius", "mexico", "moldova", "monaco", "mongolia",
    "montenegro", "morocco", "mozambique", "namibia", "nauru", "nepal",
    "netherlands", "nicaragua", "niger", "nigeria", "norway", "oman",
    "pakistan", "palau", "palestine", "panama", "paraguay", "peru",
    "philippines", "poland", "portugal", "qatar", "romania", "russia",
    "rwanda", "samoa", "scotland", "senegal", "serbia", "seychelles",
    "singapore", "slovakia", "slovenia", "somalia", "spain", "srilanka",
    "sudan", "suriname", "swaziland", "sweden", "switzerland", "syria",
    "taiwan", "tajikistan", "tanzania", "thailand", "togo", "tonga",
    "tunisia", "turkey", "turkmenistan", "tuvalu", "uganda", "ukraine",
    "uruguay", "uzbekistan", "vanuatu", "venezuela", "vietnam", "wales",
    "yemen", "zambia", "zimbabwe",
    # Major cities
    "amsterdam", "athens", "atlanta", "auckland", "baghdad", "bangkok",
    "barcelona", "beijing", "beirut", "berlin", "bogota", "boston",
    "brussels", "budapest", "cairo", "calgary", "caracas", "chicago",
    "copenhagen", "dallas", "delhi", "denver", "detroit", "dubai",
    "dublin", "edinburgh", "frankfurt", "geneva", "glasgow", "hanoi",
    "havana", "helsinki", "hongkong", "houston", "istanbul", "jakarta",
    "jerusalem", "kabul", "karachi", "kiev", "kolkata", "lagos", "lima",
    "lisbon", "london", "madrid", "manila", "melbourne", "miami",
    "milan", "minneapolis", "montreal", "moscow", "mumbai", "munich",
    "nairobi", "naples", "nyc", "osaka", "oslo", "ottawa", "paris",
    "perth", "philadelphia", "phoenix", "pittsburgh", "prague", "quebec",
    "rio", "riyadh", "rome", "saigon", "seattle", "seoul", "shanghai",
    "sofia", "stockholm", "sydney", "taipei", "tehran",
    "tokyo", "toronto", "vancouver", "vienna", "warsaw", "wellington",
    "yerevan", "zurich",
    # Continents and regions
    "africa", "americas", "antarctica", "arabia", "arctic", "asia",
    "balkans", "balticstates", "caribbean", "europe",
    "mediterranean", "middleeast", "oceania", "pacific", "patagonia",
    "scandinavia", "siberia",
    # Common Common First Names that wordfreq lowercases
    "alex", "andrea", "andrew", "anna", "anne", "annie", "anthony",
    "ben", "carol", "chris", "claire", "daniel", "david", "diana",
    "elizabeth", "emma", "george", "grace", "harry", "henry", "ian",
    "jack", "james", "jane", "jason", "jenny", "jessica", "joe", "john",
    "joseph", "julia", "karen", "katherine", "kate", "kevin", "laura",
    "linda", "lisa", "lucy", "maria", "mark", "martha", "mary",
    "matthew", "michael", "nancy", "nicholas", "olivia", "patrick",
    "paul", "peter", "philip", "rachel", "rebecca", "richard", "robert",
    "sam", "sarah", "simon", "stephen", "steven", "susan", "thomas",
    "tom", "victoria", "william", "tomas", "louis",
    # Common surnames that wordfreq lowercases
    "anderson", "brown", "clark", "davis", "garcia", "harris", "jackson",
    "johnson", "jones", "lewis", "lopez", "martin", "martinez", "miller",
    "moore", "robinson", "rodriguez", "smith", "taylor", "thompson",
    "walker", "white", "williams", "wilson", "wright", "young",
})


@dataclass
class Lexicon:
    """Bundled view of a dictionary."""
    words: set[str] = field(default_factory=set)
    words_bytes: set[bytes] = field(default_factory=set)
    freq: dict[str, float] = field(default_factory=dict)   # zipf 0..7
    pos: dict[str, str] = field(default_factory=dict)
    syllables: dict[str, int] = field(default_factory=dict)
    profile: str = "fallback"
    sources: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.words)


def _cache_dir() -> Path:
    return Path(".monkeys_cache")


def _cache_key(profile: str, min_len: int, max_len: int,
               user_dict: str | None,
               sources: tuple[str, ...]) -> str:
    user_part = user_dict.replace("\\", "_").replace("/", "_") if user_dict else "_"
    src_part = "+".join(sorted(sources))
    return f"lex_{profile}_{min_len}_{max_len}_{user_part}_{src_part}_v{CACHE_VERSION}.pkl"


def _try_load_cache(path: Path) -> Lexicon | None:
    try:
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def _save_cache(path: Path, lex: Lexicon) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(lex, fh)
    except Exception as e:
        print(f"[monkeys] warning: failed to write lexicon cache: {e}",
              file=sys.stderr)


# ---------------------------------------------------------------------- #
# External dictionary sources                                            #
# ---------------------------------------------------------------------- #

def _try_wordfreq() -> object | None:
    try:
        import wordfreq  # type: ignore
        return wordfreq
    except ImportError:
        return None


def _try_cmudict() -> object | None:
    try:
        import cmudict  # type: ignore
        return cmudict
    except ImportError:
        return None


def _wordfreq_words(min_zipf: float, top_n: int | None,
                    min_len: int, max_len: int) -> dict[str, float]:
    """Return ``{word: zipf}`` filtered by zipf cut + length window."""
    wf = _try_wordfreq()
    if wf is None:
        return {}
    out: dict[str, float] = {}
    count = 0
    for w in wf.iter_wordlist("en", wordlist="best"):
        if not w.isalpha():
            continue
        # Filter to ASCII letters only. The simulator's alphabet is
        # ASCII; words containing 'é' or other non-ASCII characters
        # can never appear in the random text stream.
        try:
            w.encode("ascii")
        except UnicodeEncodeError:
            continue
        L = len(w)
        if L < min_len or L > max_len:
            continue
        z = wf.zipf_frequency(w, "en")
        if z < min_zipf:
            break  # iter_wordlist is sorted desc; rest are rarer
        wl = w.lower()
        if wl not in out:
            out[wl] = z
            count += 1
            if top_n is not None and count >= top_n:
                break
    return out


def _cmudict_syllables() -> dict[str, int]:
    """Build word->syllable map from cmudict. Phonemes carrying a stress
    digit (0/1/2) are syllable nuclei."""
    cm = _try_cmudict()
    if cm is None:
        return {}
    syl: dict[str, int] = {}
    for w, prons in cm.dict().items():
        if not prons:
            continue
        # Pick the first pronunciation; count stress-marked phonemes.
        phones = prons[0]
        n = sum(1 for p in phones if p and p[-1].isdigit())
        if n > 0:
            syl[w.lower()] = n
    return syl


def syllables_heuristic(word: str) -> int:
    """Crude vowel-group counter for syllables. Fall back when cmudict
    doesn't list the word."""
    word = word.lower()
    if not word:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for c in word:
        is_vowel = c in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # Drop a trailing silent 'e' unless that would zero the count.
    if word.endswith("e") and count > 1 and not word.endswith("le"):
        count -= 1
    return max(1, count)


# ---------------------------------------------------------------------- #
# Profile builders                                                       #
# ---------------------------------------------------------------------- #

_PROFILE_PARAMS: dict[str, tuple[float, int | None, int]] = {
    # profile -> (min_zipf, top_n_cap, length_extension_max)
    "fallback":  (0.0, None,  18),
    "common":    (4.0, 10_000, 18),
    "balanced":  (3.0, 50_000, 18),
    "literary":  (2.0, 100_000, 24),
    "strict":    (4.0, 20_000, 18),
}


def _build_words(profile: str, min_len: int, max_len: int,
                 user_dict: str | None) -> tuple[dict[str, float],
                                                  dict[str, int],
                                                  list[str]]:
    """Return (freq_map, syllable_map, source_chain)."""
    sources: list[str] = []
    if profile not in VALID_PROFILES:
        raise ValueError(f"unknown profile: {profile!r}")
    min_zipf, top_n, max_ext = _PROFILE_PARAMS[profile]
    eff_max = max(max_len, max_ext) if profile != "fallback" else max_len

    freq: dict[str, float] = {}
    if profile == "fallback":
        # Embedded list -- treat all as zipf 3.5 (common-ish).
        for w in _build_fallback_words():
            if min_len <= len(w) <= eff_max:
                freq[w] = 3.5
        sources.append("embedded")
    else:
        wfreq = _wordfreq_words(min_zipf, top_n, min_len, eff_max)
        if wfreq:
            freq.update(wfreq)
            sources.append("wordfreq")
        else:
            # wordfreq missing -> degrade to fallback with a warning.
            for w in _build_fallback_words():
                if min_len <= len(w) <= eff_max:
                    freq[w] = 3.5
            sources.append("embedded(no-wordfreq)")

    # User-supplied dict adds words not yet in freq map at zipf 3.0.
    if user_dict:
        words_user, _src = DictionaryLoader.load(user_dict, min_len, eff_max)
        added = 0
        for w in words_user:
            if w not in freq:
                freq[w] = 3.0
                added += 1
        if added:
            sources.append(f"user({user_dict})")

    # Always include essentials so the simulation can produce 1-2 letter
    # words even when wordfreq's length filter cut them.
    for w in DictionaryLoader.ESSENTIAL_SHORT:
        freq.setdefault(w, 5.0)

    syllables: dict[str, int] = {}
    cm_map = _cmudict_syllables()
    if cm_map:
        sources.append("cmudict")
        for w in freq:
            if w in cm_map:
                syllables[w] = cm_map[w]
            else:
                syllables[w] = syllables_heuristic(w)
    else:
        for w in freq:
            syllables[w] = syllables_heuristic(w)

    if profile == "strict" and cm_map:
        # Strict profile keeps only words with known cmudict phonemes.
        freq = {w: z for w, z in freq.items() if w in cm_map}
        syllables = {w: v for w, v in syllables.items() if w in freq}

    return freq, syllables, sources


def build_lexicon(profile: str = "fallback",
                  min_len: int = 1, max_len: int = 18,
                  user_dict: str | None = None,
                  use_cache: bool = True,
                  reject_proper_nouns: bool = True,
                  allow_geographic_names: bool = False) -> Lexicon:
    """Build (or reload from cache) a Lexicon for the given profile.

    With ``reject_proper_nouns=True`` (default), the curated
    ``GEOGRAPHIC_NAMES`` set is removed from the result. The profile
    'fallback' is unaffected because the embedded list is hand-curated.
    Pass ``allow_geographic_names=True`` to keep them.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"unknown profile: {profile!r}")

    available_sources: list[str] = []
    if _try_wordfreq() is not None:
        available_sources.append("wordfreq")
    if _try_cmudict() is not None:
        available_sources.append("cmudict")
    src_tuple = tuple(available_sources)
    if reject_proper_nouns and not allow_geographic_names:
        src_tuple = src_tuple + ("noproper",)

    cache_path = _cache_dir() / _cache_key(
        profile, min_len, max_len, user_dict, src_tuple,
    )
    if use_cache:
        cached = _try_load_cache(cache_path)
        if cached is not None:
            return cached

    freq, syllables, sources = _build_words(profile, min_len, max_len, user_dict)
    if profile != "fallback" and reject_proper_nouns and not allow_geographic_names:
        before = len(freq)
        freq = {w: z for w, z in freq.items() if w not in GEOGRAPHIC_NAMES}
        syllables = {w: v for w, v in syllables.items() if w in freq}
        removed = before - len(freq)
        if removed:
            sources.append(f"-proper:{removed}")
    pos_guesser = POSGuesser()
    pos_map = {w: pos_guesser.guess(w) for w in freq}
    words = set(freq.keys())
    words_bytes = {w.encode("ascii", errors="ignore") for w in words}

    lex = Lexicon(
        words=words,
        words_bytes=words_bytes,
        freq=freq,
        pos=pos_map,
        syllables=syllables,
        profile=profile,
        sources=tuple(sources),
    )

    if use_cache:
        _save_cache(cache_path, lex)
    return lex
