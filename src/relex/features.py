"""Dependency-path features for the SVM baseline.

The linguistic bet: the shortest dependency path between two entities carries
most of the evidence for how they relate. "Aarhus Airport *serves* Aarhus" and
"Aarhus is *served by* Aarhus Airport" put the entities in opposite surface
order, but the dependency path between them is nearly the same shape. Bag of
words loses that. The path keeps it.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Sequence

from .data import RelationExample

_MAX_PATH = 12  # paths longer than this are noise, not syntax


@dataclass(frozen=True)
class PathFeatures:
    """Feature views of one example, kept separate so they can be weighted apart."""

    dep_path: str      # dependency-label path, e.g. "nsubj>|<dobj"
    lemma_path: str    # lemmatised tokens along that path
    surface: str       # the raw sentence, for a lexical channel
    between: str       # tokens strictly between the two entities


@functools.lru_cache(maxsize=1)
def _nlp():
    """Load spaCy once. Parser only — NER and lemmatiser rules we don't need are off.

    Loaded lazily so importing this module (e.g. to read the dataclass) does not
    pay a multi-second model load.
    """
    import spacy

    try:
        return spacy.load("en_core_web_sm", disable=["ner"])
    except OSError as exc:  # model not downloaded
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is missing. Install it with:\n"
            "    python -m spacy download en_core_web_sm"
        ) from exc


def _token_for_span(doc, span: tuple[int, int]):
    """The syntactic head of the token span covering these character offsets.

    Entities are often multi-token ("Aarhus Airport"). The path should hang off
    the head of the phrase, not an arbitrary member of it.
    """
    covered = [t for t in doc if t.idx < span[1] and (t.idx + len(t.text)) > span[0]]
    if not covered:
        return None
    # The head of the phrase is the one whose own head lies outside the phrase.
    inside = set(covered)
    for tok in covered:
        if tok.head not in inside or tok.head is tok:
            return tok
    return covered[0]


def _path_between(head_tok, tail_tok) -> list:
    """Shortest path through the dependency tree, via the lowest common ancestor."""
    if head_tok is None or tail_tok is None:
        return []

    def ancestry(tok):
        chain, seen = [tok], {tok.i}
        while tok.head is not tok and tok.head.i not in seen:
            tok = tok.head
            chain.append(tok)
            seen.add(tok.i)
        return chain

    head_chain = ancestry(head_tok)
    tail_chain = ancestry(tail_tok)
    tail_index = {t.i: pos for pos, t in enumerate(tail_chain)}

    for up, tok in enumerate(head_chain):
        if tok.i in tail_index:
            down = tail_index[tok.i]
            return head_chain[: up + 1] + list(reversed(tail_chain[:down]))
    return []


def extract(example: RelationExample) -> PathFeatures:
    """Build the four feature channels for one example."""
    doc = _nlp()(example.text)

    head_tok = _token_for_span(doc, example.head_span) if example.head_span else None
    tail_tok = _token_for_span(doc, example.tail_span) if example.tail_span else None
    path = _path_between(head_tok, tail_tok)

    if not path or len(path) > _MAX_PATH:
        # No usable path: fall back to the lexical channels rather than dropping
        # the example. The SVM can still learn from surface form alone.
        dep_path = lemma_path = ""
    else:
        dep_path = "|".join(t.dep_ for t in path)
        lemma_path = "|".join(t.lemma_.lower() for t in path)

    if example.head_span and example.tail_span:
        lo = min(example.head_span[1], example.tail_span[1])
        hi = max(example.head_span[0], example.tail_span[0])
        between = example.text[lo:hi].strip() if lo < hi else ""
    else:
        between = ""

    return PathFeatures(
        dep_path=dep_path,
        lemma_path=lemma_path,
        surface=example.text.lower(),
        between=between.lower(),
    )


def extract_many(examples: Sequence[RelationExample]) -> list[PathFeatures]:
    """Batch through spaCy's pipe — materially faster than one call per example."""
    docs = list(_nlp().pipe([ex.text for ex in examples], batch_size=64))
    out: list[PathFeatures] = []
    for ex, doc in zip(examples, docs):
        head_tok = _token_for_span(doc, ex.head_span) if ex.head_span else None
        tail_tok = _token_for_span(doc, ex.tail_span) if ex.tail_span else None
        path = _path_between(head_tok, tail_tok)
        if not path or len(path) > _MAX_PATH:
            dep_path = lemma_path = ""
        else:
            dep_path = "|".join(t.dep_ for t in path)
            lemma_path = "|".join(t.lemma_.lower() for t in path)
        if ex.head_span and ex.tail_span:
            lo = min(ex.head_span[1], ex.tail_span[1])
            hi = max(ex.head_span[0], ex.tail_span[0])
            between = ex.text[lo:hi].strip() if lo < hi else ""
        else:
            between = ""
        out.append(PathFeatures(dep_path, lemma_path, ex.text.lower(), between.lower()))
    return out
