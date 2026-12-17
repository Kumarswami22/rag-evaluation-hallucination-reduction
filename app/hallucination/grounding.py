"""Deterministic grounding checks. No model is involved, so results are reproducible."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.text import (
    content_tokens,
    extract_numbers,
    has_negation,
    identifiers,
    normalize_for_match,
    proper_names,
    split_sentences,
)
from app.schemas.documents import RetrievedChunk
from app.schemas.hallucination import DeterministicCheck, EvidenceReference

SUPPORT_COVERAGE = 0.6  # minimum share of content words for a claim to count as supported
STRONG_COVERAGE = 0.9  # close to verbatim: outweighs a model that says "unsupported"

_ABSENCE = re.compile(
    r"\b(documents?|sources?|context|text|polic(?:y|ies)|information|report|datasheet|it|they)\b"
    r".{0,60}\b(?:not|n't|no)\b.{0,30}"
    r"\b(state|say|mention|specif|provid|contain|includ|giv|list|name|indicat|availab|information)"
    r"|\b(?:no|not)\b.{0,40}\b(?:information|mentioned|specified|stated|provided|available)\b"
)


@dataclass(frozen=True)
class Passage:
    """A sentence, optionally with the one before it.

    Quantities must come from the sentence itself (``focus``). The preceding sentence may only
    supply the subject; otherwise a number next door could confirm a wrong quantity.
    """

    marker: int
    chunk: RetrievedChunk
    text: str
    focus: str


def is_absence_statement(sentence: str) -> bool:
    """True for remarks such as "The documents do not say who bought it".

    They describe the sources, not the world, so there is no evidence to look for.
    """
    return bool(_ABSENCE.search(normalize_for_match(sentence)))


def passages(contexts: Sequence[RetrievedChunk]) -> list[Passage]:
    """Every sentence alone and together with its predecessor ("It weighs ..." needs one)."""
    result = []
    for marker, context in enumerate(contexts, start=1):
        previous = ""
        for sentence in split_sentences(context.chunk.text):
            result.append(Passage(marker, context, sentence, sentence))
            if previous:
                result.append(Passage(marker, context, f"{previous} {sentence}", sentence))
            previous = sentence
    return result


def reference(passage: Passage) -> EvidenceReference:
    chunk = passage.chunk.chunk
    return EvidenceReference(
        marker=passage.marker,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_name=chunk.document_name,
        page_number=chunk.page_number,
        text=passage.text,
    )


def check_claim(
    claim: str,
    candidates: Sequence[Passage],
    answer_values: frozenset[str] = frozenset(),
    question: str = "",
) -> tuple[DeterministicCheck, Passage | None]:
    """Compare a claim with the passage that matches it best.

    ``answer_values`` are other numbers of the same answer. A number that equals the sum or
    difference of two of them, both present in the sources, counts as derived, not invented.

    Answers often repeat the subject of the ``question`` ("the incident in August 2022 ..."),
    which the source states in another paragraph. Such words, codes and years may therefore match
    anywhere in the chunk. Other quantities may not, or a wrong premise would confirm itself.
    """
    tokens = content_tokens(claim)
    values = claim_values(claim)
    echoed_tokens = tokens & content_tokens(question)
    echoed_values = {
        v for v in values & _values(question) if v[0].isalpha() or re.fullmatch(r"(19|20)\d\d", v)
    }
    by_chunk: dict[str, tuple[set[str], set[str]]] = {}
    best: tuple[tuple[float, int, int, int], Passage] | None = None
    for passage in candidates:
        chunk = passage.chunk.chunk
        if chunk.chunk_id not in by_chunk:
            text = f"{chunk.document_name} {chunk.text}"
            by_chunk[chunk.chunk_id] = (
                echoed_tokens & content_tokens(text),
                echoed_values & _values(text),
            )
        context_tokens, context_values = by_chunk[chunk.chunk_id]
        focus_tokens = content_tokens(passage.focus)
        matched = (tokens & _passage_tokens(passage, focus_tokens)) | context_tokens
        coverage = len(matched) / len(tokens) if tokens else 0.0
        missing = len(values - _passage_values(passage) - context_values)
        key = (coverage, len(tokens & focus_tokens), -missing, -len(passage.text))
        if best is None or key > best[0]:
            best = (key, passage)
    if best is None:
        return (
            DeterministicCheck(
                token_coverage=0,
                missing_values=sorted(values),
                invented_values=sorted(values),
                negation_mismatch=False,
                score=0,
            ),
            None,
        )

    coverage, passage = best[0][0], best[1]
    # Names are looked up in the whole chunk: a heading often holds the one that applies.
    chunk = passage.chunk.chunk
    names = proper_names(claim)
    missing_names = names - _words(f"{chunk.document_name} {chunk.text}")
    context_values = by_chunk[chunk.chunk_id][1]
    missing_values = (values - _passage_values(passage) - context_values) | missing_names
    everywhere: set[str] = set().union(*(_values(p.text) for p in candidates))
    if missing_names:
        everywhere |= set().union(*(_words(p.text) for p in candidates))
    invented = {
        v for v in missing_values - everywhere if not _is_derived(v, answer_values & everywhere)
    }
    mismatch = has_negation(claim) != has_negation(passage.focus)
    check = DeterministicCheck(
        token_coverage=round(coverage, 4),
        missing_values=sorted(missing_values),
        invented_values=sorted(invented),
        negation_mismatch=mismatch,
        score=round(coverage * (0.5 if missing_values else 1.0), 4),
    )
    return check, passage


def claim_values(claim: str) -> set[str]:
    """The numbers and identifiers a claim asserts."""
    return extract_numbers(claim, include_one=False) | identifiers(claim)


def is_supported(check: DeterministicCheck, minimum: float = SUPPORT_COVERAGE) -> bool:
    return check.token_coverage >= minimum and not check.missing_values


def find_quote(
    quote: str | None, source: int, contexts: Sequence[RetrievedChunk]
) -> Passage | None:
    """Locate a model's quote in the sources. Returns None if the model made it up."""
    wanted = normalize_for_match(quote or "").strip(" .\"'")
    if len(wanted) < 8:
        return None
    order = sorted(enumerate(contexts, start=1), key=lambda pair: pair[0] != source)
    for marker, context in order:
        if wanted in normalize_for_match(context.chunk.text):
            text = (quote or "").strip()
            return Passage(marker, context, text, text)
    return None


def _values(text: str) -> set[str]:
    return extract_numbers(text) | identifiers(text)


def _passage_tokens(passage: Passage, focus_tokens: set[str]) -> set[str]:
    return focus_tokens | {t for t in content_tokens(passage.text) if not t[0].isdigit()}


def _passage_values(passage: Passage) -> set[str]:
    return extract_numbers(passage.focus) | identifiers(passage.text)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", normalize_for_match(text)))


def _is_derived(value: str, operands: set[str] | frozenset[str]) -> bool:
    numbers = [float(o) for o in operands if re.fullmatch(r"-?\d+(\.\d+)?", o)]
    if not re.fullmatch(r"-?\d+(\.\d+)?", value) or len(numbers) < 2:
        return False
    target = abs(float(value))
    return any(
        abs(abs(a + sign * b) - target) < 1e-6
        for i, a in enumerate(numbers)
        for b in numbers[i + 1 :]
        for sign in (1, -1)
    )
