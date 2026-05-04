"""POS lexicons, sentence templates, and the heuristic POS guesser.

Lexicons are deliberately small and hand-curated; suffix heuristics
catch the long tail. ``POSGuesser`` caches results so the hot path
(WordPool tag-bucketing) is one dict lookup per word.
"""

from __future__ import annotations

import collections

ARTICLES = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "some", "any",
    "every", "no", "another", "other", "such",
})

PRONOUNS = frozenset({
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "mine", "yours", "hers", "ours", "theirs",
    "myself", "yourself", "himself", "herself", "itself",
    "ourselves", "themselves", "who", "whom", "whose",
    "which", "what", "someone", "anyone", "everyone", "nobody",
})

PREPOSITIONS = frozenset({
    "in", "on", "at", "by", "for", "with", "to", "of", "from", "about",
    "into", "onto", "upon", "over", "under", "above", "below", "through",
    "between", "among", "against", "without", "within", "across", "along",
    "around", "behind", "beside", "besides", "during", "near", "off",
    "out", "up", "down", "past", "per", "via",
})

CONJUNCTIONS = frozenset({
    "and", "but", "or", "so", "yet", "nor", "because", "although",
    "though", "if", "when", "while", "since", "unless", "until", "before",
    "after", "as", "than",
})

AUX_VERBS = frozenset({
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could",
    "may", "might", "must", "ought",
})

COMMON_VERBS = frozenset({
    "go", "went", "gone", "come", "came", "run", "ran", "walk", "walked",
    "see", "saw", "seen", "hear", "heard", "eat", "ate", "eaten",
    "sleep", "slept", "work", "play", "make", "made", "take", "took",
    "give", "gave", "given", "get", "got", "find", "found", "know",
    "knew", "known", "think", "thought", "want", "need", "like", "love",
    "help", "talk", "speak", "spoke", "write", "wrote", "read", "sit",
    "sat", "stand", "stood", "leave", "left", "jump", "jumped", "fall",
    "fell", "rise", "rose", "turn", "turned", "hold", "held", "keep",
    "kept", "put", "send", "sent", "buy", "bought", "sell", "sold",
    "build", "built", "break", "broke", "fix", "open", "close", "start",
    "stop", "end", "win", "won", "lose", "lost", "throw", "threw",
    "catch", "caught", "ask", "asked", "answer", "call", "tell", "told",
    "say", "said", "use", "used", "try", "tried", "bring", "brought",
    "show", "showed", "shown", "follow", "lead", "led", "meet", "met",
    "feel", "felt", "become", "became", "live", "lived", "die", "died",
    "believe", "learn", "teach", "taught", "wait", "watch", "listen",
    "pay", "paid", "drink", "drank", "drive", "drove", "fly", "flew",
    "swim", "swam", "dance", "sing", "sang", "draw", "drew", "paint",
    "cook", "cooked", "rest", "stay", "stayed", "move", "moved",
    "carry", "carried", "shake", "shook", "ride", "rode", "ridden",
    "wear", "wore", "worn", "wash", "wished", "wish", "smile", "smiled",
    "laugh", "cry", "shout", "whisper", "burn", "burned", "shine",
    "shone", "grow", "grew", "grown", "bend", "bent", "kick", "push",
    "pull", "lift", "drop", "dropped", "climb", "climbed",
})

COMMON_NOUNS = frozenset({
    "man", "woman", "child", "boy", "girl", "baby", "people", "person",
    "friend", "family", "mother", "father", "son", "daughter", "brother",
    "sister", "parent", "uncle", "aunt", "cousin", "neighbor", "stranger",
    "king", "queen", "prince", "princess", "teacher", "student", "doctor",
    "nurse", "worker", "farmer", "artist", "writer", "reader", "player",
    "soldier", "captain", "guest", "host",
    "dog", "cat", "bird", "fish", "horse", "cow", "pig", "sheep", "goat",
    "lion", "tiger", "bear", "wolf", "fox", "rabbit", "mouse", "rat",
    "snake", "fly", "bee", "duck", "chicken", "eagle", "owl", "deer",
    "house", "home", "room", "door", "window", "roof", "wall", "floor",
    "ceiling", "kitchen", "bedroom", "garden", "yard", "street", "road",
    "path", "bridge", "tower", "building", "castle", "church", "school",
    "office", "shop", "store", "market", "bank", "library", "park",
    "tree", "flower", "grass", "leaf", "plant", "fruit", "apple",
    "orange", "banana", "grape", "lemon", "berry", "seed", "root",
    "stem", "branch", "wood", "forest", "jungle", "bush",
    "car", "bus", "truck", "train", "plane", "ship", "boat", "bike",
    "wheel", "engine", "book", "paper", "pen", "pencil", "letter", "word", "page", "story",
    "tale", "poem", "song", "music",
    "table", "chair", "bed", "sofa", "lamp", "clock", "mirror", "picture",
    "frame", "box", "bag", "basket", "bottle", "cup", "glass", "plate",
    "bowl", "spoon", "fork", "knife",
    "day", "night", "morning", "evening", "afternoon", "noon", "dawn",
    "dusk", "sun", "moon", "star", "sky", "cloud", "rain", "snow",
    "wind", "storm", "rainbow",
    "water", "fire", "earth", "air", "ice", "smoke",
    "mountain", "hill", "valley", "river", "lake", "pond", "sea",
    "ocean", "island", "beach", "desert", "field",
    "city", "town", "village", "country", "world", "land", "place",
    "area", "zone", "region",
    "food", "bread", "cheese", "meat", "egg", "milk", "butter", "sugar",
    "salt", "rice", "soup", "cake", "pie",
    "year", "month", "week", "hour", "minute", "second", "time",
    "hand", "arm", "leg", "foot", "head", "face", "eye", "ear", "nose",
    "mouth", "tooth", "tongue", "heart", "soul", "mind", "brain",
    "bone", "skin", "hair", "finger",
    "life", "death", "dream", "hope", "fear", "love", "peace", "war",
    "joy", "voice", "noise", "color", "shape", "size", "light",
    "shadow", "sound", "idea", "thing", "way", "question",
    "answer", "reason", "cause", "result", "name", "game", "rule",
})

COMMON_ADJ = frozenset({
    "big", "small", "large", "little", "tiny", "huge", "good", "bad",
    "new", "old", "young", "hot", "cold", "warm", "cool", "fast", "slow",
    "happy", "sad", "angry", "afraid", "beautiful", "pretty", "ugly",
    "tall", "short", "long", "deep", "shallow", "hard", "soft", "strong",
    "weak", "rich", "poor", "dark", "bright", "clean", "dirty", "full",
    "empty", "true", "false", "real", "free", "easy", "kind", "mean",
    "nice", "rude", "calm", "wild", "quiet", "loud", "sweet", "sour",
    "bitter", "salty", "round", "square", "flat", "sharp", "dull",
    "heavy", "light", "shiny", "fresh", "stale", "wise", "foolish",
    "brave", "clever", "stupid", "lazy", "busy", "tired", "fine",
    "safe", "sick", "wet", "dry", "alone",
})

COMMON_ADV = frozenset({
    "quickly", "slowly", "easily", "hardly", "quietly", "loudly",
    "often", "never", "always", "sometimes", "soon", "late", "early",
    "here", "there", "now", "then", "well", "badly", "very", "really",
    "only", "just", "almost", "also", "even", "rather", "quite",
    "enough", "too", "still", "yet", "ever", "away", "back", "forward",
    "together", "apart", "alone", "perhaps", "maybe",
})

# Verb subcategories. Some verbs appear in more than one set (e.g.
# "eat" is transitive when it has a direct object, intransitive when
# bare). The builder treats categories as compatible options rather
# than mutually exclusive labels.
VERBS_LINKING = frozenset({
    "is", "am", "are", "was", "were", "be", "been", "being",
    "seem", "seems", "seemed", "become", "became", "becomes",
    "feel", "feels", "felt", "look", "looks", "looked",
    "sound", "sounds", "sounded", "appear", "appears", "appeared",
    "remain", "remains", "remained", "stay", "stays", "stayed",
})
VERBS_TRANSITIVE = frozenset({
    "see", "saw", "seen", "hear", "heard", "eat", "ate", "eaten",
    "make", "made", "take", "took", "taken", "give", "gave", "given",
    "get", "got", "find", "found", "know", "knew", "known",
    "think", "thought", "want", "wanted", "need", "needed",
    "like", "liked", "love", "loved", "help", "helped",
    "throw", "threw", "catch", "caught", "ask", "asked",
    "answer", "call", "called", "tell", "told", "say", "said",
    "use", "used", "try", "tried", "bring", "brought",
    "show", "showed", "shown", "follow", "lead", "led",
    "meet", "met", "watch", "watched", "kick", "push", "pushed",
    "pull", "pulled", "carry", "carried",
    "write", "wrote", "read", "build", "built",
    "break", "broke", "fix", "fixed",
    "open", "opened", "close", "closed",
    "start", "started", "stop", "stopped",
    "win", "won", "lose", "lost",
    "buy", "bought", "sell", "sold",
    "hold", "held", "keep", "kept", "put",
    "send", "sent", "drop", "dropped", "lift", "lifted",
    "draw", "drew", "paint", "painted", "cook", "cooked",
})
VERBS_INTRANSITIVE = frozenset({
    "go", "went", "gone", "come", "came",
    "run", "ran", "walk", "walked",
    "sleep", "slept", "sit", "sat", "stand", "stood",
    "leave", "left", "jump", "jumped",
    "fall", "fell", "rise", "rose",
    "arrive", "arrived", "die", "died", "live", "lived",
    "laugh", "cry", "shout", "whisper",
    "burn", "burned", "shine", "shone",
    "grow", "grew", "grown",
    "fly", "flew", "swim", "swam",
    "dance", "danced", "sing", "sang", "sung",
    "work", "worked", "play", "played",
    "wait", "waited", "rest", "rested",
    "stay", "stayed", "move", "moved",
    "ride", "rode", "ridden",
    "smile", "smiled", "climb", "climbed",
    "shake", "shook", "wear", "wore", "worn",
    "wash", "washed", "wish", "wished",
})


def verb_categories(word: str) -> set[str]:
    """Return the set of {"linking","transitive","intransitive"} a verb
    plausibly belongs to. Unknown verbs default to ``{"intransitive"}``
    -- a bare verb is always parseable."""
    cats: set[str] = set()
    if word in VERBS_LINKING:
        cats.add("linking")
    if word in VERBS_TRANSITIVE:
        cats.add("transitive")
    if word in VERBS_INTRANSITIVE:
        cats.add("intransitive")
    return cats or {"intransitive"}


# Semantic classes. Conservative -- a missing word is treated as
# 'unknown' (neutral), not penalised.
ANIMATE_NOUNS = frozenset({
    "man", "woman", "child", "boy", "girl", "baby", "people", "person",
    "friend", "family", "mother", "father", "son", "daughter",
    "brother", "sister", "parent", "uncle", "aunt", "cousin",
    "neighbor", "stranger", "king", "queen", "prince", "princess",
    "teacher", "student", "doctor", "nurse", "worker", "farmer",
    "artist", "writer", "reader", "player", "soldier", "captain",
    "guest", "host",
    "dog", "cat", "bird", "fish", "horse", "cow", "pig", "sheep",
    "goat", "lion", "tiger", "bear", "wolf", "fox", "rabbit", "mouse",
    "rat", "snake", "fly", "bee", "duck", "chicken", "eagle", "owl",
    "deer",
})

ANIMATE_PRONOUNS = frozenset({
    "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them",
})

CONCRETE_NOUNS = ANIMATE_NOUNS | frozenset({
    "house", "home", "room", "door", "window", "roof", "wall", "floor",
    "ceiling", "kitchen", "bedroom", "garden", "yard", "street", "road",
    "path", "bridge", "tower", "building", "castle", "church", "school",
    "office", "shop", "store", "market", "bank", "library", "park",
    "tree", "flower", "grass", "leaf", "plant", "fruit", "apple",
    "orange", "banana", "grape", "lemon", "berry", "seed", "root",
    "stem", "branch", "wood", "forest", "jungle", "bush",
    "car", "bus", "truck", "train", "plane", "ship", "boat", "bike",
    "wheel", "engine",
    "book", "paper", "pen", "pencil", "letter", "page",
    "table", "chair", "bed", "sofa", "lamp", "clock", "mirror",
    "picture", "frame", "box", "bag", "basket", "bottle", "cup",
    "glass", "plate", "bowl", "spoon", "fork", "knife",
    "sun", "moon", "star", "sky", "cloud", "rain", "snow", "wind",
    "storm", "rainbow", "water", "fire", "earth", "air", "ice",
    "smoke", "mountain", "hill", "valley", "river", "lake", "pond",
    "sea", "ocean", "island", "beach", "desert", "field",
    "city", "town", "village",
    "food", "bread", "cheese", "meat", "egg", "milk", "butter",
    "sugar", "salt", "rice", "soup", "cake", "pie",
    "hand", "arm", "leg", "foot", "head", "face", "eye", "ear",
    "nose", "mouth", "tooth", "tongue", "heart", "bone", "skin",
    "hair", "finger",
})

ABSTRACT_NOUNS = frozenset({
    "idea", "hope", "fear", "love", "peace", "war", "joy", "reason",
    "cause", "result", "thing", "way", "time", "life", "death",
    "dream", "year", "month", "week", "hour", "minute", "second",
    "color", "shape", "size", "light", "shadow", "sound", "name",
    "game", "rule", "story", "question", "answer", "mind", "brain",
    "soul", "voice", "word", "tale", "poem", "song", "music", "noise",
})

CONCRETE_VERBS = frozenset({
    "run", "walk", "jump", "sit", "stand", "hold", "catch", "throw",
    "kick", "push", "pull", "lift", "drop", "climb", "fall", "carry",
    "ride", "drive", "fly", "swim", "dance", "eat", "drink", "sleep",
    "cook", "build", "break", "open", "close", "buy", "sell", "write",
    "read", "paint", "draw", "wash", "wear", "sing", "laugh", "cry",
    "shout", "whisper", "burn", "shine", "grow", "shake", "smile",
    "show", "send", "ask", "tell", "say", "speak", "watch", "listen",
    "hear", "see",
})

ABSTRACT_VERBS = frozenset({
    "think", "know", "believe", "want", "need", "like", "feel", "seem",
    "become", "mean", "matter", "happen", "exist", "be", "is", "am",
    "are", "was", "were", "been", "being", "have", "has", "had",
    "remain", "appear",
})

# Verbs that strongly imply a sentient/animate subject. Includes
# conjugated forms (3sg -s, past, gerund) so the scorer doesn't need
# a lemmatiser for the common cases.
SENTIENT_VERBS = frozenset({
    "think", "thinks", "thought",
    "know", "knows", "knew", "known",
    "believe", "believes", "believed",
    "want", "wants", "wanted",
    "need", "needs", "needed",
    "feel", "feels", "felt",
    "like", "likes", "liked",
    "love", "loves", "loved",
    "hate", "hates", "hated",
    "say", "says", "said",
    "speak", "speaks", "spoke", "spoken",
    "talk", "talks", "talked",
    "write", "writes", "wrote", "written",
    "read", "reads",
    "ask", "asks", "asked",
    "answer", "answers", "answered",
    "tell", "tells", "told",
    "laugh", "laughs", "laughed",
    "cry", "cries", "cried",
    "sing", "sings", "sang", "sung",
    "dance", "dances", "danced",
    "watch", "watches", "watched",
    "listen", "listens", "listened",
    "hear", "hears", "heard",
    "see", "sees", "saw", "seen",
})


# Templates: ordered POS sequences the builder will try to fill.
TEMPLATES: list[list[str]] = [
    ["ART", "ADJ", "NOUN", "VERB", "ART", "NOUN"],
    ["ART", "NOUN", "VERB", "ART", "NOUN"],
    ["PRON", "VERB", "ART", "NOUN"],
    ["NOUN", "VERB", "PREP", "ART", "NOUN"],
    ["ART", "NOUN", "AUX", "ADJ"],
    ["PRON", "AUX", "ADV", "VERB"],
    ["NOUN", "VERB", "ADV"],
    ["ART", "ADJ", "NOUN", "VERB", "PREP", "ART", "NOUN"],
    ["PRON", "VERB", "ADV"],
    ["ART", "NOUN", "AUX", "VERB", "ADV"],
    ["NOUN", "AUX", "ADJ"],
    ["PRON", "VERB", "ADJ", "NOUN"],
    ["ART", "ADJ", "NOUN"],
    ["PRON", "AUX", "ART", "NOUN"],
    ["ART", "NOUN", "CONJ", "ART", "NOUN"],
    ["NOUN", "AUX", "VERB", "PREP", "ART", "NOUN"],
]

# Tiny phrase Markov: pairs that often follow each other.
PHRASE_PAIRS: list[tuple[str, str]] = [
    ("ART", "NOUN"), ("ART", "ADJ"), ("ADJ", "NOUN"),
    ("PRON", "VERB"), ("PRON", "AUX"), ("NOUN", "VERB"),
    ("NOUN", "AUX"), ("AUX", "VERB"), ("AUX", "ADJ"),
    ("VERB", "ART"), ("VERB", "ADV"), ("VERB", "PREP"),
    ("PREP", "ART"), ("PREP", "NOUN"), ("CONJ", "ART"),
    ("CONJ", "PRON"), ("CONJ", "NOUN"),
]

# Precomputed adjacency for the phrase Markov walk so the sentence
# builder doesn't rebuild a list comprehension each step.
PHRASE_NEXT: dict[str, list[str]] = collections.defaultdict(list)
for _a, _b in PHRASE_PAIRS:
    PHRASE_NEXT[_a].append(_b)
del _a, _b


class POSGuesser:
    """Heuristic POS tagger. Lookup, suffix rules, else UNK. Caches."""

    def __init__(self) -> None:
        self.cache: dict[str, str] = {}

    def guess(self, word: str) -> str:
        cached = self.cache.get(word)
        if cached is not None:
            return cached
        tag = self._compute(word)
        self.cache[word] = tag
        return tag

    def _compute(self, word: str) -> str:
        if word in ARTICLES:
            return "ART"
        if word in PRONOUNS:
            return "PRON"
        if word in PREPOSITIONS:
            return "PREP"
        if word in CONJUNCTIONS:
            return "CONJ"
        if word in AUX_VERBS:
            return "AUX"
        if word in COMMON_VERBS:
            return "VERB"
        if word in COMMON_ADV:
            return "ADV"
        if word in COMMON_ADJ:
            return "ADJ"
        if word in COMMON_NOUNS:
            return "NOUN"

        # Suffix heuristics. Lowest confidence; only used for unknowns.
        if word.endswith("ly") and len(word) > 3:
            return "ADV"
        if word.endswith("ing") and len(word) > 4:
            return "VERB"
        if word.endswith("ed") and len(word) > 3:
            return "VERB"
        for suf in ("ous", "ful", "able", "ive", "ish"):
            if word.endswith(suf) and len(word) > len(suf) + 1:
                return "ADJ"
        if word.endswith("al") and len(word) > 4:
            return "ADJ"
        # Plural-ish: ends with s, not 'ss', length > 3.
        if word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            return "NOUN"
        return "UNK"
