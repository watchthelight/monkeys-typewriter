"""Phase 10B: semantic-role compatibility checker.

A small curated role lexicon paired with a verb-frame table. Verbs
declare what kinds of subjects, objects, and prepositions they
tolerate; the scorer compares those against the actual candidate.

This is intentionally shallow -- only enough to catch the obvious
"box believing" / "pond is son" failures while still letting the
mixed-up surrealism characteristic of monkey-typewriter output
through.
"""

from __future__ import annotations

# All role tags used. Free-form sets per noun.
ROLE_TAGS = frozenset({
    "human", "animate", "animal", "plant", "place", "settlement",
    "artifact", "container", "part", "natural_object",
    "abstract", "food", "body_part", "communication",
    "tool", "liquid", "mass", "vehicle", "professional",
})


# A lean curated noun-roles map. Words missing here get role={} and the
# scorer treats them as "unknown" (neutral).
NOUN_ROLES: dict[str, set[str]] = {
    # human / professional
    "man": {"human", "animate"},
    "woman": {"human", "animate"},
    "boy": {"human", "animate"},
    "girl": {"human", "animate"},
    "child": {"human", "animate"},
    "baby": {"human", "animate"},
    "people": {"human", "animate"},
    "person": {"human", "animate"},
    "friend": {"human", "animate"},
    "mother": {"human", "animate"},
    "father": {"human", "animate"},
    "son": {"human", "animate"},
    "daughter": {"human", "animate"},
    "brother": {"human", "animate"},
    "sister": {"human", "animate"},
    "engineer": {"human", "animate", "professional"},
    "witness": {"human", "animate"},
    "doctor": {"human", "animate", "professional"},
    "nurse": {"human", "animate", "professional"},
    "teacher": {"human", "animate", "professional"},
    "worker": {"human", "animate", "professional"},
    "farmer": {"human", "animate", "professional"},
    "artist": {"human", "animate", "professional"},
    "writer": {"human", "animate", "professional"},
    "soldier": {"human", "animate", "professional"},
    "captain": {"human", "animate", "professional"},
    "king": {"human", "animate"}, "queen": {"human", "animate"},
    # animals
    "dog": {"animal", "animate"}, "cat": {"animal", "animate"},
    "bird": {"animal", "animate"}, "fish": {"animal", "animate"},
    "horse": {"animal", "animate"}, "cow": {"animal", "animate"},
    "pig": {"animal", "animate"}, "sheep": {"animal", "animate"},
    "lion": {"animal", "animate"}, "tiger": {"animal", "animate"},
    "bear": {"animal", "animate"}, "wolf": {"animal", "animate"},
    "fox": {"animal", "animate"}, "rabbit": {"animal", "animate"},
    "mouse": {"animal", "animate"}, "deer": {"animal", "animate"},
    "owl": {"animal", "animate"}, "eagle": {"animal", "animate"},
    "duck": {"animal", "animate"}, "bee": {"animal", "animate"},
    "snake": {"animal", "animate"},
    # places
    "river": {"place", "natural_object", "liquid"},
    "lake": {"place", "natural_object", "liquid"},
    "pond": {"place", "natural_object", "liquid"},
    "sea": {"place", "natural_object", "liquid"},
    "ocean": {"place", "natural_object", "liquid"},
    "mountain": {"place", "natural_object"},
    "hill": {"place", "natural_object"},
    "valley": {"place", "natural_object"},
    "forest": {"place", "natural_object"},
    "field": {"place", "natural_object"},
    "city": {"place", "settlement"},
    "town": {"place", "settlement"},
    "village": {"place", "settlement"},
    "country": {"place"},
    "house": {"place", "artifact"}, "home": {"place", "artifact"},
    "room": {"place", "artifact", "part"},
    "garden": {"place", "natural_object"},
    "yard": {"place"}, "street": {"place"}, "road": {"place"},
    # artifacts / parts
    "machine": {"artifact"}, "engine": {"artifact"},
    "book": {"artifact"}, "pen": {"artifact"}, "paper": {"artifact"},
    "letter": {"artifact"}, "page": {"artifact"},
    "table": {"artifact"}, "chair": {"artifact"},
    "bed": {"artifact"}, "sofa": {"artifact"},
    "lamp": {"artifact"}, "clock": {"artifact"},
    "box": {"artifact", "container"},
    "bag": {"artifact", "container"},
    "bottle": {"artifact", "container"},
    "cup": {"artifact", "container"},
    "glass": {"artifact", "container"},
    "plate": {"artifact"}, "bowl": {"artifact", "container"},
    "spoon": {"artifact", "tool"}, "fork": {"artifact", "tool"},
    "knife": {"artifact", "tool"},
    "door": {"artifact", "part"}, "window": {"artifact", "part"},
    "wall": {"artifact", "part"}, "floor": {"artifact", "part"},
    "roof": {"artifact", "part"},
    "bridge": {"artifact"}, "tower": {"artifact"},
    # vehicles
    "car": {"artifact", "vehicle"}, "bus": {"artifact", "vehicle"},
    "truck": {"artifact", "vehicle"}, "train": {"artifact", "vehicle"},
    "plane": {"artifact", "vehicle"}, "ship": {"artifact", "vehicle"},
    "boat": {"artifact", "vehicle"}, "bike": {"artifact", "vehicle"},
    # plants / natural
    "tree": {"plant", "natural_object"},
    "flower": {"plant", "natural_object"},
    "grass": {"plant", "natural_object"},
    "leaf": {"plant", "natural_object", "part"},
    "branch": {"plant", "natural_object", "part"},
    "fruit": {"plant", "food", "natural_object"},
    "wood": {"natural_object", "mass"},
    "stone": {"natural_object", "mass"},
    # body parts
    "hand": {"body_part"}, "arm": {"body_part"},
    "leg": {"body_part"}, "foot": {"body_part"},
    "head": {"body_part"}, "face": {"body_part"},
    "eye": {"body_part"}, "ear": {"body_part"},
    "nose": {"body_part"}, "mouth": {"body_part"},
    "heart": {"body_part"}, "tongue": {"body_part"},
    "tooth": {"body_part"}, "skin": {"body_part"},
    "bone": {"body_part"}, "hair": {"body_part"},
    "finger": {"body_part"},
    # food
    "bread": {"food", "mass"}, "meat": {"food", "mass"},
    "cheese": {"food"}, "egg": {"food"}, "milk": {"liquid", "food"},
    "butter": {"food", "mass"}, "sugar": {"food", "mass"},
    "salt": {"food", "mass"}, "rice": {"food", "mass"},
    "soup": {"food", "liquid"}, "cake": {"food"}, "pie": {"food"},
    "apple": {"food", "fruit", "plant"},
    "banana": {"food", "fruit", "plant"},
    # liquids / substances
    "water": {"liquid", "natural_object", "mass"},
    "fire": {"natural_object", "mass"},
    "ice": {"natural_object", "mass", "liquid"},
    # abstract
    "idea": {"abstract"}, "hope": {"abstract"},
    "fear": {"abstract"}, "love": {"abstract"},
    "peace": {"abstract"}, "war": {"abstract"},
    "joy": {"abstract"}, "reason": {"abstract"},
    "cause": {"abstract"}, "result": {"abstract"},
    "thing": {"abstract"}, "way": {"abstract"},
    "time": {"abstract"}, "life": {"abstract"},
    "death": {"abstract"}, "dream": {"abstract"},
    "story": {"abstract", "communication"},
    "music": {"abstract"}, "sound": {"abstract"},
    "noise": {"abstract"}, "voice": {"abstract"},
    "name": {"abstract"}, "game": {"abstract"},
    "rule": {"abstract"},
    "bonus": {"abstract"},
    # Common surface words observed in nonsense outputs that benefit
    # from a role tag for the gate.
    "moon": {"natural_object"}, "sun": {"natural_object"},
    "sky": {"natural_object"},
    "deployments": {"abstract"},
    "councils": {"human", "abstract"},
    "limbs": {"body_part"},
    "passions": {"abstract"},
}


# Verb frames. Each verb maps to a dict of expected subject/object
# roles, plus a "linking" flag where applicable. ``any`` -> no
# constraint. Frames are intentionally permissive: we only want to
# catch the loud failure cases.
VERB_FRAMES: dict[str, dict[str, object]] = {
    # Cognitive / communicative -- need an animate subject.
    "believe":  {"subj": {"human", "animate"},
                 "obj":  {"abstract", "communication", "any"}},
    "believes": {"subj": {"human", "animate"}, "obj": {"abstract", "any"}},
    "believing": {"subj": {"human", "animate"}, "obj": {"abstract", "any"}},
    "think":    {"subj": {"human", "animate"}, "obj": {"abstract", "any"}},
    "thinks":   {"subj": {"human", "animate"}, "obj": {"abstract", "any"}},
    "know":     {"subj": {"human", "animate"}, "obj": {"any"}},
    "knows":    {"subj": {"human", "animate"}, "obj": {"any"}},
    "say":      {"subj": {"human", "animate"}, "obj": {"any"}},
    "said":     {"subj": {"human", "animate"}, "obj": {"any"}},
    "says":     {"subj": {"human", "animate"}, "obj": {"any"}},
    "describe": {"subj": {"human", "animate"}, "obj": {"any"}},
    "described":{"subj": {"human", "animate"}, "obj": {"any"}},
    "describes":{"subj": {"human", "animate"}, "obj": {"any"}},
    # Physical action -- need animate or vehicle/natural-object subject.
    "carry":    {"subj": {"animate", "vehicle", "natural_object"},
                 "obj": {"any"}},
    "carried":  {"subj": {"animate", "vehicle", "natural_object"},
                 "obj": {"any"}},
    "carries":  {"subj": {"animate", "vehicle", "natural_object"},
                 "obj": {"any"}},
    "ran":      {"subj": {"animate"}, "obj": set(),
                 "preps": {"to", "through", "into", "across", "from",
                            "along", "past"}},
    "run":      {"subj": {"animate"}, "obj": set(),
                 "preps": {"to", "through", "into", "across", "from"}},
    "walk":     {"subj": {"animate"}, "obj": set(),
                 "preps": {"to", "through", "along", "across"}},
    "walked":   {"subj": {"animate"}, "obj": set(),
                 "preps": {"to", "through", "along", "across"}},
    "fly":      {"subj": {"animal", "vehicle"}, "obj": set()},
    "flew":     {"subj": {"animal", "vehicle"}, "obj": set()},
    "swim":     {"subj": {"animate"}, "obj": set()},
    "swam":     {"subj": {"animate"}, "obj": set()},
    "jump":     {"subj": {"animate"}, "obj": set()},
    "jumped":   {"subj": {"animate"}, "obj": set()},
    # Manipulation -- need animate subject + artifact-ish object.
    "repair":   {"subj": {"human", "animate"}, "obj": {"artifact"}},
    "repaired": {"subj": {"human", "animate"}, "obj": {"artifact"}},
    "build":    {"subj": {"human", "animate"}, "obj": {"artifact"}},
    "built":    {"subj": {"human", "animate"}, "obj": {"artifact"}},
    "open":     {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    "opened":   {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    "close":    {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    "closed":   {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    "paint":    {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    "painted":  {"subj": {"human", "animate"}, "obj": {"artifact", "part"}},
    # Consumption -- need animate subject + food object.
    "eat":      {"subj": {"animate"}, "obj": {"food"}},
    "ate":      {"subj": {"animate"}, "obj": {"food"}},
    "eats":     {"subj": {"animate"}, "obj": {"food"}},
    "drink":    {"subj": {"animate"}, "obj": {"liquid", "food"}},
    "drank":    {"subj": {"animate"}, "obj": {"liquid", "food"}},
    "grill":    {"subj": {"human"}, "obj": {"food"}},
    "grilling": {"subj": {"human"}, "obj": {"food"}},
    # Linking
    "is":   {"linking": True},
    "are":  {"linking": True},
    "was":  {"linking": True},
    "were": {"linking": True},
    "be":   {"linking": True},
    "been": {"linking": True},
    "being": {"linking": True},
    "seem": {"linking": True}, "seems": {"linking": True},
    "become": {"linking": True}, "became": {"linking": True},
}


def noun_roles(word: str) -> set[str]:
    """Return the role tags for a word. Empty set means unknown."""
    return NOUN_ROLES.get(word.lower(), set())


def verb_frame(word: str) -> dict[str, object] | None:
    return VERB_FRAMES.get(word.lower())


def _compatible(actual_roles: set[str], required: set[str] | object) -> int:
    """Compatibility tier: 2=match, 1=unknown, 0=mismatch."""
    if not isinstance(required, set):
        return 1  # malformed frame; treat as unknown
    if "any" in required:
        return 2
    if not actual_roles:
        return 1  # unknown noun -> neutral
    if actual_roles & required:
        return 2
    return 0


class SemanticRoleScorer:
    @staticmethod
    def score(cand, metaphor_mode: str = "off") -> int:
        """Return 0..100. 60 is neutral; mismatches subtract, hits add."""
        words = [w.lower() for w in cand.words]
        pos = cand.pos
        n = len(words)
        if n < 2:
            return 60
        s = 60.0

        # First subject + first verb.
        subj_idx = next((i for i, p in enumerate(pos)
                        if p in ("NOUN", "PRON")), -1)
        verb_idx = next((i for i, p in enumerate(pos) if p == "VERB"), -1)

        if subj_idx >= 0 and verb_idx >= 0:
            subj_word = words[subj_idx]
            verb_word = words[verb_idx]
            subj_roles: set[str]
            if pos[subj_idx] == "PRON":
                if subj_word in {"i", "you", "he", "she", "we", "they",
                                  "me", "him", "her", "us", "them"}:
                    subj_roles = {"human", "animate"}
                else:
                    subj_roles = set()
            else:
                subj_roles = noun_roles(subj_word)
            frame = verb_frame(verb_word)
            if frame is not None and not frame.get("linking"):
                tier = _compatible(subj_roles, frame.get("subj", "any"))
                if tier == 2:
                    s += 14
                elif tier == 0:
                    s -= 18 if metaphor_mode == "off" else 8

                # Find first NOUN after the verb -- treat as object.
                obj_idx = -1
                for i in range(verb_idx + 1, n):
                    if pos[i] == "NOUN":
                        obj_idx = i
                        break
                if obj_idx >= 0 and "obj" in frame:
                    obj_roles = noun_roles(words[obj_idx])
                    obj_required = frame.get("obj", "any")
                    if isinstance(obj_required, set) and obj_required:
                        tier_o = _compatible(obj_roles, obj_required)
                        if tier_o == 2:
                            s += 8
                        elif tier_o == 0:
                            s -= 12 if metaphor_mode == "off" else 4

                # First PREP after verb -- check preferred set.
                prep_idx = -1
                for i in range(verb_idx + 1, n):
                    if pos[i] == "PREP":
                        prep_idx = i
                        break
                if prep_idx >= 0 and "preps" in frame:
                    pref = frame.get("preps", set())
                    if isinstance(pref, set) and pref:
                        if words[prep_idx] in pref:
                            s += 4
                        else:
                            s -= 8 if metaphor_mode == "off" else 3

        # Linking-verb identity check: NP1 IS NP2 should share a role
        # category, otherwise it's claim-like nonsense ("pond is son").
        if subj_idx >= 0:
            for i in range(subj_idx + 1, n - 1):
                if (pos[i] == "AUX" and words[i] in
                        ("is", "are", "was", "were", "be")):
                    # Look for next NOUN as predicate.
                    for j in range(i + 1, n):
                        if pos[j] == "NOUN":
                            r1 = (noun_roles(words[subj_idx])
                                  if pos[subj_idx] == "NOUN" else set())
                            r2 = noun_roles(words[j])
                            if r1 and r2:
                                shared = r1 & r2
                                if shared:
                                    s += 6
                                else:
                                    if metaphor_mode == "off":
                                        s -= 14
                                    elif metaphor_mode == "light":
                                        s -= 6
                                    # surreal: no penalty.
                            break
                    break

        return int(round(max(0.0, min(100.0, s))))
