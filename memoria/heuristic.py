"""
Model-free fact extraction, used when no LLM is configured (including every
memory the Claude Code and Codex hooks capture).

A regular expression cannot parse prose, so this extractor is deliberately
conservative. It reads a statement only when it is a plain clause about a
named thing -- ``The app database is Postgres``, ``Memoria uses SQLite``,
``We switched to uv`` -- and it lets a statement replace an earlier one only
when the new value is itself a name or number. Everything else is still
searchable: the original text is indexed as passages, and a turn that yields
no facts is stored as a whole-text note.

The previous extractor matched any two words on either side of ``is``/``has``
anywhere in a sentence. On a real 2,419-turn hook store that produced facts
such as ``This | is | progress toward`` and ``What | is | now formalized``,
and because those facts replaced one another, recall flagged about half of
all stored turns as containing a superseded fact.
"""

from __future__ import annotations

import re

# Verbs that introduce a fact, longest first so "switched to" wins over a bare verb.
_VERBS = ("switched to", "moved to", "migrated to", "prefers", "prefer", "decided",
          "uses", "use", "is", "was", "has")
_PREDICATE = {"prefer": "prefers", "use": "uses", "migrated to": "switched to"}

# A fact about one of these replaces the previous value of the same predicate,
# but only when the new value looks like a value (see _is_value).
_STATEFUL = {"is", "prefers", "switched_to", "moved_to"}

_DETERMINERS = {"the", "our", "my", "your", "their"}
_SELF = {"we", "i"}

# Words that never start or head a subject: pronouns, demonstratives,
# question words, conjunctions, auxiliaries, and discourse fillers.
_NON_SUBJECT = {
    "a", "about", "after", "again", "all", "also", "an", "and", "any", "anything",
    "are", "as", "at", "be", "because", "been", "before", "both", "but", "by", "can",
    "could", "did", "do", "does", "each", "either", "else", "even", "every",
    "everything", "for", "from", "had", "have", "he", "her", "here", "hers", "him",
    "his", "how", "however", "if", "in", "into", "is", "it", "its", "just", "least",
    "less", "let", "many", "may", "maybe", "me", "might", "more", "most", "much",
    "must", "neither", "no", "nobody", "none", "nor", "not", "nothing", "now", "of",
    "on", "once", "one", "only", "or", "other", "otherwise", "part", "perhaps",
    "rest", "same", "she", "should", "since", "so", "some", "something", "still",
    "such", "than", "that", "then", "there", "these", "they", "this", "those",
    "though", "thus", "to", "too", "under", "until", "us", "very", "was", "were",
    "what", "whatever", "when", "where", "whether", "which", "while", "who",
    "whoever", "whole", "whom", "whose", "why", "will", "with", "without", "would",
    "yet", "you",
    # Heads that describe the conversation rather than the world.
    "answer", "blocker", "bottleneck", "caveat", "challenge", "change", "conclusion",
    "difference", "finding", "frontier", "gap", "goal", "idea", "ingredient", "issue",
    "key", "latter", "former", "next", "obstruction", "plan", "point", "problem",
    "question", "reason", "remaining", "requirement", "result", "step", "summary",
    "takeaway", "target", "task", "thing", "way",
}
# Words that mark an object as a hedge or an aside rather than a value.
_HEDGES = {"not", "no", "never", "still", "also", "already", "currently", "being",
           "probably", "likely", "maybe", "perhaps", "partly", "mostly", "almost",
           "either", "neither", "nor", "until", "unless"}
# First-person subjects only state preferences and decisions.
_SELF_PREDICATES = {"uses", "prefers", "decided", "switched_to", "moved_to"}

_CODE_BLOCK = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARKUP = re.compile(r"[*_`#>|]+")
# Clause boundaries: sentence punctuation, semicolons, colons, dashes, newlines, bullets.
_CLAUSE = re.compile(r"(?:[.!?;:]+(?=\s|$)|\s[-–—]+\s|\n+|^\s*(?:[-*+]|\d+[.)])\s+)", re.MULTILINE)
_OBJECT_END = re.compile(r",|\s(?:and|but|because|so|which|while|whereas|although|though|if|when|unless|since)\s", re.IGNORECASE)
_TOKEN = re.compile(r"[\w][\w.\-/+#']*")
_NUMBERISH = re.compile(r"^v?\d[\w.\-:/%]*$", re.IGNORECASE)
_VERB_PATTERN = re.compile(
    r"\s(" + "|".join(re.escape(verb) for verb in _VERBS) + r")\s", re.IGNORECASE
)

_MAX_SUBJECT_WORDS = 4
_MAX_OBJECT_WORDS = 8
_MAX_OBJECT_CHARS = 80


def _is_named(word: str, first: bool) -> bool:
    """A word that looks like a proper name, identifier, version or number."""
    if _NUMBERISH.match(word):
        return True
    if any(ch.isdigit() for ch in word) or any(ch in word for ch in "./_+#"):
        # Identifiers, paths, versions: file.py, snake_case, C++, gpt-4o.
        return any(ch.isalpha() for ch in word)
    if word[:1].isupper():
        # A capital at the start of a clause proves nothing; inner capitals do.
        return not first or any(ch.isupper() for ch in word[1:])
    return False


def _subject(words: list[str]) -> tuple[str, bool] | None:
    """The subject noun phrase and whether it is definite or named; None if unusable."""
    if not words or len(words) > _MAX_SUBJECT_WORDS + 1:
        return None
    lowered = [word.lower() for word in words]
    if lowered[0] in _DETERMINERS:
        words, lowered, definite = words[1:], lowered[1:], True
    else:
        definite = False
    if not words or len(words) > _MAX_SUBJECT_WORDS:
        return None
    if len(words) == 1 and lowered[0] in _SELF:
        return ("We" if lowered[0] == "we" else "User"), True
    if any(word in _NON_SUBJECT or word in _SELF for word in lowered):
        return None
    named = any(_is_named(word, first=(i == 0 and not definite)) for i, word in enumerate(words))
    # A bare lowercase phrase ("memoria uses SQLite") is accepted only with a
    # named object, and never replaces an earlier fact.
    return " ".join(words), definite or named


def _object(text: str) -> str | None:
    end = _OBJECT_END.search(text)
    if end:
        text = text[:end.start()]
    words = _TOKEN.findall(text)
    if not words or len(words) > _MAX_OBJECT_WORDS:
        return None
    value = " ".join(words).strip(".-/")
    if not value or len(value) > _MAX_OBJECT_CHARS:
        return None
    return value


def _is_value(obj: str) -> bool:
    """True when an object names a specific value that can replace an older one.

    The head word must be a name, identifier or number (``Postgres for now``,
    ``v3.2``), and the object must not be negated or hedged.
    """
    words = obj.split()
    if not words or any(word.lower() in _HEDGES for word in words):
        return False
    head = words[1] if words[0].lower() in {"a", "an", "the"} and len(words) > 1 else words[0]
    return _is_named(head, first=False)


def extract_facts(text: str) -> list[dict]:
    """Facts stated as plain clauses about named or definite subjects."""
    text = _CODE_BLOCK.sub("\n", text)
    text = _LINK.sub(r"\1", text)
    text = _MARKUP.sub("", text)
    facts: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for clause in _CLAUSE.split(text):
        clause = " " + " ".join(clause.split()) + " "
        match = _VERB_PATTERN.search(clause)
        if match is None:
            continue
        subject = _subject(_TOKEN.findall(clause[:match.start()]))
        if subject is None:
            continue
        obj = _object(clause[match.end():])
        if obj is None:
            continue
        verb = match.group(1).lower()
        predicate = _PREDICATE.get(verb, verb).replace(" ", "_")
        name, strong = subject
        if name in {"We", "User"} and predicate not in _SELF_PREDICATES:
            continue
        value = _is_value(obj)
        if not strong and not value:
            continue
        key = (name.lower(), predicate, obj.lower())
        if key in seen:
            continue
        seen.add(key)
        facts.append({
            "subject": name,
            "predicate": predicate,
            "object": obj,
            "confidence": 0.5,
            "replace_existing": strong and value and predicate in _STATEFUL,
        })
    return facts


def extract(text: str) -> dict:
    """Heuristic extraction in the same shape as the LLM extractor's output."""
    facts = extract_facts(text)
    entities: list[dict] = []
    seen: set[str] = set()
    for fact in facts:
        name = fact["subject"]
        if name.lower() not in seen:
            seen.add(name.lower())
            entities.append({"name": name, "type": "concept"})
    return {"entities": entities, "facts": facts, "causal": [], "decisions": []}
