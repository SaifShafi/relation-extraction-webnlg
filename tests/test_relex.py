"""Tests for the parts that carry no heavy dependencies.

`data`, `evaluate`, and `mark_entities` import nothing beyond the standard
library, which is why they can be tested without spaCy, torch or scikit-learn
installed. That is a design property worth keeping: the logic most likely to be
silently wrong is also the logic that is cheapest to test.
"""
import pytest

from relex.bert_model import mark_entities
from relex.data import (
    RelationExample,
    filter_rare_relations,
    label_space,
    stratified_split,
)
from relex.evaluate import score


def ex(text, head, tail, relation="serves"):
    return RelationExample(text=text, head=head, tail=tail, relation=relation).with_spans()


class TestSpans:
    def test_spans_locate_entities(self):
        e = ex("Aarhus Airport serves Aarhus.", "Aarhus Airport", "Aarhus")
        assert e.has_spans
        assert e.text[slice(*e.head_span)] == "Aarhus Airport"
        assert e.text[slice(*e.tail_span)] == "Aarhus"

    def test_tail_not_matched_inside_head(self):
        """"Aarhus" occurs inside "Aarhus Airport" — the tail must not bind there.

        This is the bug the offset-aware search exists to avoid: a naive
        `text.find(tail)` returns position 0, inside the head entity.
        """
        e = ex("Aarhus Airport serves Aarhus.", "Aarhus Airport", "Aarhus")
        assert e.tail_span[0] >= e.head_span[1]

    def test_missing_entity_leaves_span_none(self):
        e = ex("Aarhus Airport serves the city.", "Aarhus Airport", "Copenhagen")
        assert not e.has_spans


class TestMarkers:
    def test_markers_wrap_the_right_text(self):
        marked = mark_entities(ex("Aarhus Airport serves Aarhus.", "Aarhus Airport", "Aarhus"))
        assert "[E1] Aarhus Airport [/E1]" in marked
        assert "[E2] Aarhus [/E2]" in marked

    def test_insertion_does_not_corrupt_later_offsets(self):
        """Right-to-left insertion: every original token survives intact."""
        marked = mark_entities(ex("Alan Bean was born in Wheeler.", "Alan Bean", "Wheeler", "birthPlace"))
        assert "[E1] Alan Bean [/E1]" in marked
        assert "[E2] Wheeler [/E2]" in marked
        assert "was born in" in marked

    def test_falls_back_without_spans(self):
        e = ex("A sentence with neither.", "Missing", "AlsoMissing")
        marked = mark_entities(e)
        assert "[E1]" in marked and "[E2]" in marked


class TestSplit:
    def _corpus(self):
        rows = []
        for relation, n in (("serves", 30), ("birthPlace", 20), ("capital", 12)):
            rows += [
                RelationExample(f"sentence {i}", "H", "T", relation) for i in range(n)
            ]
        return rows

    def test_every_relation_appears_on_both_sides(self):
        train, test = stratified_split(self._corpus(), train=0.8, seed=1)
        assert set(label_space(train)) == set(label_space(test))

    def test_split_is_a_partition(self):
        corpus = self._corpus()
        train, test = stratified_split(corpus, seed=1)
        assert len(train) + len(test) == len(corpus)

    def test_seed_is_deterministic(self):
        a = stratified_split(self._corpus(), seed=7)[1]
        b = stratified_split(self._corpus(), seed=7)[1]
        assert [x.relation for x in a] == [x.relation for x in b]

    def test_rare_relations_dropped(self):
        corpus = self._corpus() + [RelationExample("x", "H", "T", "vanishing")]
        kept = filter_rare_relations(corpus, min_count=10)
        assert "vanishing" not in label_space(kept)
        assert "capital" in label_space(kept)


class TestScoring:
    def test_perfect_prediction(self):
        gold = ["a", "b", "a", "c"]
        s = score(gold, list(gold))
        assert s.accuracy == 1.0
        assert s.macro_f1 == 1.0

    def test_hand_computed_case(self):
        """Worked by hand so the assertion is independent of the implementation.

        gold: a a b b   pred: a b b b
          a: tp=1 fp=0 fn=1 -> P=1.0  R=0.5   F1=2/3
          b: tp=2 fp=1 fn=0 -> P=2/3  R=1.0   F1=0.8
        macro = (2/3 + 0.8) / 2 = 0.7333...
        """
        s = score(["a", "a", "b", "b"], ["a", "b", "b", "b"])
        assert s.accuracy == pytest.approx(0.75)
        assert s.per_relation["a"]["f1"] == pytest.approx(2 / 3)
        assert s.per_relation["b"]["f1"] == pytest.approx(0.8)
        assert s.macro_f1 == pytest.approx((2 / 3 + 0.8) / 2)

    def test_macro_and_weighted_diverge_on_imbalance(self):
        """The reason both are reported: a model good only at the head class.

        99 of one class predicted perfectly, one rare class missed entirely.
        Weighted-F1 stays high; macro-F1 collapses. If only weighted were
        reported, the failure would be invisible.
        """
        gold = ["common"] * 99 + ["rare"]
        pred = ["common"] * 100
        s = score(gold, pred)
        assert s.weighted_f1 > 0.9
        assert s.macro_f1 < 0.6

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="length mismatch"):
            score(["a", "b"], ["a"])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="nothing to score"):
            score([], [])
