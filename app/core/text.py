"""Deterministic text utilities shared by BM25, hallucination checks and metrics."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_PART = re.compile(r"[._/-]")
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_DECIMAL = re.compile(r"\d+\.\d+$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[*-])|\n+")

STOPWORDS = frozenset(
    """a an and any are as at be been being but by can could did do does doing for from had has have
    he her his how i if in into is it its may me might more most must my no nor not of on or our
    she should so some such than that the their them then there these they this those to was we
    were what when where which while who whom whose why will with would you
    your also about""".split()
)
NEGATIONS = frozenset(
    "no not never none neither nor without cannot can't isn't wasn't doesn't didn't won't".split()
)
_NUMBER_WORDS = {
    word: str(i)
    for i, word in enumerate(
        """zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen
        fifteen sixteen seventeen eighteen nineteen twenty""".split()
    )
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90"}


def normalize_for_match(text: str) -> str:
    """Lower-case, NFKC-normalise and collapse whitespace and markdown emphasis."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate({0x2019: "'", 0x2013: "-", 0x2014: "-"})  # curly quote, en/em dash
    return re.sub(r"\s+", " ", re.sub(r"[*_`|#]+", " ", text)).strip()


def stem(token: str) -> str:
    """Tiny suffix stripper: enough to match plurals and common verb endings."""
    if len(token) <= 3 or any(c.isdigit() for c in token):
        return token
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token[:-1] if token.endswith("s") and not token.endswith("ss") else token


def tokenize(text: str) -> list[str]:
    """Tokenise for BM25.

    Compound identifiers such as ``NV-200`` are emitted whole *and* in parts, so exact
    identifier queries score highly while partial mentions still match.
    """
    tokens: list[str] = []
    for match in _TOKEN.finditer(normalize_for_match(text)):
        token = match.group()
        parts = _PART.split(token)
        if len(parts) > 1:
            tokens.append(token)
        tokens.extend(stem(p) for p in parts if p and p not in STOPWORDS)
    return tokens


def identifiers(text: str) -> set[str]:
    """Codes such as ``aq-310`` or ``inc-2023-02``: they start with a letter and hold a digit."""
    return {
        t
        for t in _TOKEN.findall(normalize_for_match(text))
        if t[0].isalpha() and any(c.isdigit() for c in t)
    }


def proper_names(text: str) -> set[str]:
    """Capitalised words that do not start a sentence, lower-cased."""
    return {
        word.lower()
        for sentence in split_sentences(text)
        for word in re.findall(r"(?<=[\s(])[A-Z][a-z]{2,}\b", sentence)
    } - STOPWORDS


def content_tokens(text: str) -> set[str]:
    """Distinct meaningful tokens. Identifiers stay whole; number words become digits."""
    tokens: set[str] = set()
    for token in _TOKEN.findall(re.sub(r"(?<=\d),(?=\d)", "", normalize_for_match(text))):
        whole = (token[0].isalpha() and any(c.isdigit() for c in token)) or _DECIMAL.match(token)
        for part in [token] if whole else _PART.split(token):
            if part and part not in STOPWORDS:
                tokens.add(stem(_NUMBER_WORDS.get(part, part)))
    return tokens


def extract_numbers(text: str, *, include_one: bool = True) -> set[str]:
    """Canonical numeric values (``1,200.50`` -> ``1200.5``; ``three`` -> ``3``).

    Digits inside identifiers are names, not quantities, and are ignored. ``include_one=False``
    skips the word "one", which is usually not a quantity.
    """
    text = normalize_for_match(text)
    text = re.sub(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b", " ", text)
    text = re.sub(r"\bminus (?=\d)", "-", re.sub(r"plus or minus |\u00b1 ?|\+/- ?", " ", text))
    found = set()
    for raw in _NUMBER.findall(text):
        sign = "-" if raw.startswith("-") else ""
        value = raw.lstrip("-").replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        value = value.lstrip("0") or "0"
        found.add(sign + ("0" + value if value.startswith(".") else value))
    words = {w for w in re.findall(r"[a-z]+", text) if w in _NUMBER_WORDS}
    if not include_one:
        words.discard("one")
    return found | {_NUMBER_WORDS[w] for w in words}


def has_negation(text: str) -> bool:
    return bool(NEGATIONS & set(re.findall(r"[a-z']+", normalize_for_match(text))))


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without a model. Newlines also end a sentence."""
    return [s.strip() for s in _SENTENCE.split(text) if s and any(c.isalnum() for c in s)]


def token_coverage(needle: str, haystack: str) -> float:
    """Fraction of the content tokens of ``needle`` that occur in ``haystack``."""
    wanted = content_tokens(needle)
    return len(wanted & content_tokens(haystack)) / len(wanted) if wanted else 0.0
