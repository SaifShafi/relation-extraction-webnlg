# Relation Extraction on WebNLG

Two approaches to classifying the relation between an entity pair in a sentence — a
feature-engineered SVM over dependency paths, and a BERT encoder using entity markers —
built to be compared on equal terms.

> **No results are reported here.** The models are implemented and the harness runs, but
> nothing in this repository has been trained on the full dataset, so there are no F1
> numbers to publish. Reporting scores I have not measured would make every other claim
> here worth less. Run `relex compare` to produce your own.

---

## The task

Given a sentence and two entities in it, say how they are related:

```
"Aarhus Airport serves the city of Aarhus."
  head: Aarhus Airport   tail: Aarhus   →   serves
```

[WebNLG](https://gitlab.com/shimorina/webnlg-dataset) pairs sets of RDF triples with
human-written verbalisations of them, which makes it usable as relation-extraction
training data: each triple is a labelled example against each way a human phrased it.

## Two approaches

### Dependency-path SVM (`baseline_svm.py`)

The linguistic bet: the shortest dependency path between two entities carries most of the
evidence for how they relate.

> Aarhus Airport **serves** Aarhus.
> Aarhus **is served by** Aarhus Airport.

Opposite surface order, near-identical dependency path. Bag-of-words loses that; the path
keeps it.

Four TF-IDF channels, weighted and concatenated:

| Channel | Weight | |
|---|---|---|
| `dep` | 1.5 | dependency-label path, char n-grams (labels are a small closed vocabulary, so sub-token overlap is signal) |
| `between` | 1.2 | tokens strictly between the entities |
| `lemma` | 1.0 | lemmatised tokens along the path |
| `surface` | 0.6 | the raw sentence, as a lexical safety net |

The dependency path is the hypothesis under test, so it is weighted above the lexical
channels rather than drowned by them.

**On kernels.** The kernel changes the shape of the decision boundary. It does not decide
which *kind* of relation is detected — there is no sense in which an RBF kernel is the
"temporal" one. Linear is the default because the feature space is high-dimensional and
sparse, which is where linear SVMs are hard to beat and much cheaper to fit. `--kernel
rbf` and `--kernel poly` are available to test that claim rather than trust it.

### BERT with entity markers (`bert_model.py`)

The sentence is kept whole and the arguments are wrapped in learned marker tokens:

```
[E1] Aarhus Airport [/E1] serves the city of [E2] Aarhus [/E2].
```

Classification reads the `[E1]` and `[E2]` hidden states rather than `[CLS]` — the
entity-marker scheme from Soares et al. (2019), *Matching the Blanks*.

It matters on WebNLG because sentences routinely mention more than two entities. Handed
only the pair with no context, a model cannot tell which mention the relation concerns.
Markers disambiguate the arguments while keeping every word of context.

The two marker states are **concatenated, not averaged**: `serves(Airport, City)` and
`serves(City, Airport)` are different relations, and mean-pooling would encode them
identically.

## Comparing them honestly

Both models:

- consume the same `RelationExample` records from `data.py`
- train and test on the same stratified split, from the same seed
- are scored by the same `evaluate.score` function

That last point is the one that is easy to get wrong. Two models scored by two
nearly-identical functions produce two numbers that look comparable and are not. With one
scoring function, either both are right or both are wrong — and the difference between
them stays meaningful either way.

**Macro and weighted F1 are both reported.** WebNLG relations are heavily imbalanced, so
weighted-F1 can look strong while a model is merely good at the three commonest relations
and useless on the tail. Macro-F1 exposes that. `compare()` also prints each model's five
weakest relations, because the headline number says who won and the tail says what it
would cost you.

## Usage

```bash
pip install -e ".[all]"
python -m spacy download en_core_web_sm

git clone https://gitlab.com/shimorina/webnlg-dataset.git
```

```bash
relex --data path/to/webnlg.json svm                      # baseline only
relex --data path/to/webnlg.json bert --epochs 4          # transformer only
relex --data path/to/webnlg.json compare                  # both, one split, side by side
```

Useful flags: `--min-count` (drop relations too rare to score meaningfully — with three
examples, one lands in test and its F1 is a coin flip), `--seed`, `--train-frac`,
`--kernel`, `--model-name`.

## Layout

```
src/relex/
  data.py           WebNLG loading, span alignment, stratified split
  features.py       dependency-path extraction via spaCy
  baseline_svm.py   four-channel TF-IDF + SVM
  bert_model.py     entity-marker encoder and training loop
  evaluate.py       the single scoring function
  cli.py            train / evaluate / compare
tests/
  test_relex.py     15 tests
```

`data.py`, `evaluate.py` and `mark_entities` depend on nothing outside the standard
library, so the full test suite runs without spaCy, torch or scikit-learn installed. The
logic most likely to be quietly wrong — span alignment, marker insertion offsets, the F1
arithmetic — is also the cheapest to test.

```bash
pytest        # 15 passed
```

## Provenance

Written from scratch in 2025. The task was set as coursework at the University of
Manchester (COMP61332 Text Mining); this is a fresh implementation with a different
architecture, not the submitted solution, and contains no assessed material.

Training the transformer wants a GPU. The SVM baseline runs on a laptop.

## Licence

MIT — see [LICENSE](LICENSE).
