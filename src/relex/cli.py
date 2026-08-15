"""Command line entry point: train, evaluate, compare."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import data as data_mod
from .evaluate import compare, score


def _load(args) -> tuple[list, list]:
    examples = data_mod.load_webnlg(args.data)
    examples = data_mod.filter_rare_relations(examples, min_count=args.min_count)
    if not examples:
        sys.exit(
            f"No examples survived loading {args.data}. "
            f"Either the file is not a WebNLG release, or --min-count "
            f"({args.min_count}) is too high."
        )
    train, test = data_mod.stratified_split(examples, train=args.train_frac, seed=args.seed)
    print(
        f"loaded {len(examples)} examples  "
        f"{len(data_mod.label_space(examples))} relations  "
        f"train {len(train)} / test {len(test)}"
    )
    return train, test


def cmd_svm(args) -> None:
    from .baseline_svm import SVMRelationClassifier

    train, test = _load(args)
    model = SVMRelationClassifier(kernel=args.kernel, C=args.C).fit(train)
    result = score([ex.relation for ex in test], model.predict(test))
    print(f"\nSVM ({args.kernel})  {result.summary()}")
    if args.save:
        model.save(args.save)
        print(f"saved to {args.save}")


def cmd_bert(args) -> None:
    from .bert_model import MarkerRelationClassifier, TrainConfig

    train, test = _load(args)
    config = TrainConfig(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    model = MarkerRelationClassifier(data_mod.label_space(train), config).fit(train)
    result = score([ex.relation for ex in test], model.predict(test))
    print(f"\nBERT markers ({args.model_name})  {result.summary()}")
    if args.save:
        model.save(args.save)
        print(f"saved to {args.save}")


def cmd_compare(args) -> None:
    """Train both on the same split and print them side by side."""
    from .baseline_svm import SVMRelationClassifier
    from .bert_model import MarkerRelationClassifier, TrainConfig

    train, test = _load(args)
    gold = [ex.relation for ex in test]
    results = {}

    print("\n--- SVM baseline ---")
    svm = SVMRelationClassifier(kernel=args.kernel, C=args.C).fit(train)
    results["dep-path SVM"] = score(gold, svm.predict(test))

    print("\n--- BERT entity markers ---")
    bert = MarkerRelationClassifier(data_mod.label_space(train), TrainConfig(
        model_name=args.model_name, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed,
    )).fit(train)
    results["BERT markers"] = score(gold, bert.predict(test))

    print(compare(results))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="relex", description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="WebNLG JSON release")
    parser.add_argument("--min-count", type=int, default=10)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--save", type=Path, default=None)

    sub = parser.add_subparsers(dest="command", required=True)

    svm = sub.add_parser("svm", help="dependency-path SVM baseline")
    svm.add_argument("--kernel", default="linear", choices=["linear", "rbf", "poly"])
    svm.add_argument("--C", type=float, default=1.0)
    svm.set_defaults(func=cmd_svm)

    bert = sub.add_parser("bert", help="BERT with entity markers")
    bert.add_argument("--model-name", default="bert-base-cased")
    bert.add_argument("--epochs", type=int, default=4)
    bert.add_argument("--batch-size", type=int, default=16)
    bert.add_argument("--lr", type=float, default=2e-5)
    bert.set_defaults(func=cmd_bert)

    both = sub.add_parser("compare", help="train both, score on one split")
    both.add_argument("--kernel", default="linear", choices=["linear", "rbf", "poly"])
    both.add_argument("--C", type=float, default=1.0)
    both.add_argument("--model-name", default="bert-base-cased")
    both.add_argument("--epochs", type=int, default=4)
    both.add_argument("--batch-size", type=int, default=16)
    both.add_argument("--lr", type=float, default=2e-5)
    both.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
