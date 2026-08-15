"""Feature-engineered SVM baseline.

A baseline earns its place by being genuinely competitive, not by being weak
enough to make the transformer look good. So this one gets real feature
engineering: separate vectorisers per channel, weighted and concatenated.

On kernels: the kernel determines the *shape of the decision boundary*, nothing
more. It does not decide which kind of relation gets detected. Linear is the
default here because the feature space is high-dimensional and sparse, which is
exactly the regime where linear SVMs are hard to beat and much cheaper to fit.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

from .data import RelationExample
from .features import PathFeatures, extract_many


def _build_pipeline(kernel: str = "linear", C: float = 1.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.svm import LinearSVC, SVC

    def channel(index: int):
        return FunctionTransformer(
            lambda rows, i=index: [r[i] for r in rows], validate=False
        )

    # Character n-grams on the dependency path: dep labels are a small closed
    # vocabulary, so sub-token overlap between paths carries real signal.
    features = FeatureUnion(
        [
            ("dep", Pipeline([
                ("pick", channel(0)),
                ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)),
            ])),
            ("lemma", Pipeline([
                ("pick", channel(1)),
                ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ])),
            ("surface", Pipeline([
                ("pick", channel(2)),
                ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ])),
            ("between", Pipeline([
                ("pick", channel(3)),
                ("vec", TfidfVectorizer(ngram_range=(1, 3), min_df=2)),
            ])),
        ],
        # The dependency path is the hypothesis under test, so it is weighted
        # above the lexical channels rather than being drowned by them.
        transformer_weights={"dep": 1.5, "lemma": 1.0, "surface": 0.6, "between": 1.2},
    )

    classifier = (
        LinearSVC(C=C, class_weight="balanced")
        if kernel == "linear"
        else SVC(kernel=kernel, C=C, class_weight="balanced")
    )
    return Pipeline([("features", features), ("clf", classifier)])


def _rows(feats: Sequence[PathFeatures]) -> list[tuple[str, str, str, str]]:
    return [(f.dep_path, f.lemma_path, f.surface, f.between) for f in feats]


class SVMRelationClassifier:
    """Dependency-path SVM over WebNLG relations."""

    def __init__(self, kernel: str = "linear", C: float = 1.0) -> None:
        self.pipeline = _build_pipeline(kernel, C)
        self.kernel = kernel

    def fit(self, examples: Sequence[RelationExample]) -> "SVMRelationClassifier":
        rows = _rows(extract_many(examples))
        self.pipeline.fit(rows, [ex.relation for ex in examples])
        return self

    def predict(self, examples: Sequence[RelationExample]) -> list[str]:
        rows = _rows(extract_many(examples))
        return list(self.pipeline.predict(rows))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "SVMRelationClassifier":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)
