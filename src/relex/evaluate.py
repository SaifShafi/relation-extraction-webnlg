"""Scoring. Both models call `score()` here; neither computes its own metrics.

Two models scored by two nearly-identical functions produce two numbers that
look comparable and are not. With one function, either both are right or both
are wrong, and the difference between them stays meaningful either way.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class Scores:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    support: int
    per_relation: dict[str, dict[str, float]] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"accuracy {self.accuracy:.4f}  "
            f"macro-F1 {self.macro_f1:.4f}  "
            f"weighted-F1 {self.weighted_f1:.4f}  "
            f"n={self.support}"
        )


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score(gold: Sequence[str], predicted: Sequence[str]) -> Scores:
    """Accuracy plus macro and weighted F1, computed without sklearn.

    Macro *and* weighted are both reported deliberately. WebNLG relations are
    heavily imbalanced, so weighted-F1 can look strong while the model is simply
    good at the three commonest relations and useless on the tail. Macro-F1
    exposes that; reporting only one of the two hides it.
    """
    if len(gold) != len(predicted):
        raise ValueError(f"length mismatch: {len(gold)} gold vs {len(predicted)} predicted")
    if not gold:
        raise ValueError("nothing to score")

    labels = sorted(set(gold) | set(predicted))
    counts = Counter(gold)
    correct = sum(g == p for g, p in zip(gold, predicted))

    per_relation: dict[str, dict[str, float]] = {}
    macro_sum = 0.0
    weighted_sum = 0.0

    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision, recall, f1 = _prf(tp, fp, fn)
        support = counts.get(label, 0)
        per_relation[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        macro_sum += f1
        weighted_sum += f1 * support

    return Scores(
        accuracy=correct / len(gold),
        macro_f1=macro_sum / len(labels) if labels else 0.0,
        weighted_f1=weighted_sum / len(gold),
        support=len(gold),
        per_relation=per_relation,
    )


def compare(results: dict[str, Scores], *, worst: int = 5) -> str:
    """Side-by-side table, plus where each model is weakest.

    The weakest-relations section is the part worth reading. A headline F1 says
    which model won; the tail says what it would cost you in practice.
    """
    lines = ["", f"{'model':<22}{'accuracy':>10}{'macro-F1':>10}{'weighted-F1':>13}{'n':>8}"]
    lines.append("-" * 63)
    for name, s in results.items():
        lines.append(
            f"{name:<22}{s.accuracy:>10.4f}{s.macro_f1:>10.4f}{s.weighted_f1:>13.4f}{s.support:>8}"
        )

    for name, s in results.items():
        ranked = sorted(
            (r for r in s.per_relation.items() if r[1]["support"] > 0),
            key=lambda kv: kv[1]["f1"],
        )[:worst]
        lines.append(f"\nweakest relations — {name}")
        for label, m in ranked:
            lines.append(
                f"  {label:<38} F1 {m['f1']:.3f}  (n={int(m['support'])})"
            )
    return "\n".join(lines)
