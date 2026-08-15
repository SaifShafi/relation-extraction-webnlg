"""WebNLG loading, normalised into one record type both models consume.

The point of this module is that the SVM baseline and the BERT classifier see
*identical* examples and *identical* splits. If they don't, any difference in
their scores is partly a difference in what they were shown, and the comparison
stops meaning anything.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence


@dataclass(frozen=True)
class RelationExample:
    """One (sentence, entity pair, relation) triple.

    `head_span` and `tail_span` are character offsets into `text`. Storing spans
    rather than just the surface strings matters: the same string can appear
    twice in a sentence, and the entity-marker encoder needs to know which
    occurrence is the argument.
    """

    text: str
    head: str
    tail: str
    relation: str
    head_span: tuple[int, int] | None = None
    tail_span: tuple[int, int] | None = None

    def with_spans(self) -> "RelationExample":
        """Fill in character spans by locating each entity in the text.

        Falls back to leaving a span as None when the entity string does not
        appear verbatim — WebNLG surface forms don't always match the triple
        (e.g. `Georgia_(U.S._state)` vs "Georgia"). Callers decide whether to
        drop those; `load_webnlg` does, because a marker model can't use them.
        """
        head_at = self.text.find(self.head)
        tail_at = self.text.find(self.tail, head_at + len(self.head) if head_at >= 0 else 0)
        if tail_at < 0:  # tail may precede head in the sentence
            tail_at = self.text.find(self.tail)
        return RelationExample(
            text=self.text,
            head=self.head,
            tail=self.tail,
            relation=self.relation,
            head_span=(head_at, head_at + len(self.head)) if head_at >= 0 else None,
            tail_span=(tail_at, tail_at + len(self.tail)) if tail_at >= 0 else None,
        )

    @property
    def has_spans(self) -> bool:
        return self.head_span is not None and self.tail_span is not None


def _clean_entity(raw: str) -> str:
    """WebNLG entities arrive as `Aarhus_Airport` or `"Denmark"`."""
    return raw.strip().strip('"').replace("_", " ").strip()


def load_webnlg(path: str | Path, *, require_spans: bool = True) -> list[RelationExample]:
    """Read a WebNLG JSON release into RelationExample records.

    WebNLG pairs a set of RDF triples with one or more human-written
    verbalisations. Each triple becomes an example against each verbalisation:
    the same relation stated several different ways is signal, not duplication.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = payload.get("entries", payload if isinstance(payload, list) else [])

    examples: list[RelationExample] = []
    for entry in entries:
        # The release nests each entry under its own index key.
        body = next(iter(entry.values())) if isinstance(entry, dict) and len(entry) == 1 else entry
        triples = body.get("modifiedtripleset") or body.get("originaltriplesets") or []
        sentences = [
            lex.get("lex", "") for lex in body.get("lexicalisations", body.get("lexes", []))
            if lex.get("comment", "good") != "bad"
        ]
        for triple in triples:
            if isinstance(triple, dict):
                head, rel, tail = triple.get("subject"), triple.get("property"), triple.get("object")
            else:
                parts = str(triple).split("|")
                if len(parts) != 3:
                    continue
                head, rel, tail = parts
            if not (head and rel and tail):
                continue
            for sentence in sentences:
                if not sentence.strip():
                    continue
                ex = RelationExample(
                    text=sentence.strip(),
                    head=_clean_entity(head),
                    tail=_clean_entity(tail),
                    relation=str(rel).strip(),
                ).with_spans()
                if require_spans and not ex.has_spans:
                    continue
                examples.append(ex)
    return examples


def filter_rare_relations(
    examples: Sequence[RelationExample], *, min_count: int = 10
) -> list[RelationExample]:
    """Drop relations with too few examples to learn or to score meaningfully.

    A relation with three examples lands one instance in the test split. Its
    per-class F1 is then 0.0 or 1.0 on a single coin flip, which drags the macro
    average around for reasons that have nothing to do with either model.
    """
    counts: dict[str, int] = {}
    for ex in examples:
        counts[ex.relation] = counts.get(ex.relation, 0) + 1
    return [ex for ex in examples if counts[ex.relation] >= min_count]


def stratified_split(
    examples: Sequence[RelationExample],
    *,
    train: float = 0.8,
    seed: int = 13,
) -> tuple[list[RelationExample], list[RelationExample]]:
    """Split per-relation so both sides carry every class.

    Stratifying by hand rather than reaching for sklearn keeps this module free
    of a modelling dependency — the BERT path shouldn't have to install
    scikit-learn just to read its data.
    """
    by_relation: dict[str, list[RelationExample]] = {}
    for ex in examples:
        by_relation.setdefault(ex.relation, []).append(ex)

    rng = random.Random(seed)
    train_set: list[RelationExample] = []
    test_set: list[RelationExample] = []
    for relation, group in sorted(by_relation.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * train))
        train_set.extend(shuffled[:cut])
        test_set.extend(shuffled[cut:])

    rng.shuffle(train_set)
    rng.shuffle(test_set)
    return train_set, test_set


def label_space(examples: Iterable[RelationExample]) -> list[str]:
    """Sorted relation labels — sorted so label ids are stable across runs."""
    return sorted({ex.relation for ex in examples})


def to_jsonl(examples: Iterable[RelationExample], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(asdict(ex)) + "\n")


def from_jsonl(path: str | Path) -> Iterator[RelationExample]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            for key in ("head_span", "tail_span"):
                if record.get(key) is not None:
                    record[key] = tuple(record[key])
            yield RelationExample(**record)
