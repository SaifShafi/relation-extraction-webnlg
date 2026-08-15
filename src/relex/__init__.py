"""Relation extraction on WebNLG: a dependency-path SVM and a marker-based BERT.

Both models consume the same `RelationExample` records, train on the same split,
and are scored by the same `evaluate.score` function.
"""
from .data import (
    RelationExample,
    filter_rare_relations,
    label_space,
    load_webnlg,
    stratified_split,
)
from .evaluate import Scores, compare, score

__all__ = [
    "RelationExample",
    "Scores",
    "compare",
    "filter_rare_relations",
    "label_space",
    "load_webnlg",
    "score",
    "stratified_split",
]
__version__ = "0.1.0"
