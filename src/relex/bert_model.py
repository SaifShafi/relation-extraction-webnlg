"""BERT relation classifier using entity markers.

Encoding choice, which is the whole design: rather than feeding the two entity
strings to the model on their own, the sentence is kept intact and the argument
spans are wrapped in learned marker tokens:

    Aarhus Airport serves Aarhus.
    [E1] Aarhus Airport [/E1] serves [E2] Aarhus [/E2].

The classifier then reads the [E1] and [E2] marker positions rather than [CLS].
This is the entity-marker scheme from Soares et al. (2019), "Matching the
Blanks", which found it consistently beat both [CLS] pooling and
entity-only input.

It matters here because WebNLG sentences frequently mention more than two
entities. Given only the pair and no context, a model cannot tell which mention
the relation is actually about. Markers make the arguments unambiguous while
keeping every word of context.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .data import RelationExample

HEAD_START, HEAD_END = "[E1]", "[/E1]"
TAIL_START, TAIL_END = "[E2]", "[/E2]"
MARKERS = [HEAD_START, HEAD_END, TAIL_START, TAIL_END]


def mark_entities(example: RelationExample) -> str:
    """Insert markers at the character spans, right offset first.

    Right-first is not a style choice: inserting on the left would shift every
    offset to its right, silently corrupting the second insertion.
    """
    if not example.has_spans:
        return f"{HEAD_START} {example.head} {HEAD_END} {TAIL_START} {example.tail} {TAIL_END}"

    inserts = [
        (example.head_span[0], f"{HEAD_START} "),
        (example.head_span[1], f" {HEAD_END}"),
        (example.tail_span[0], f"{TAIL_START} "),
        (example.tail_span[1], f" {TAIL_END}"),
    ]
    text = example.text
    for offset, token in sorted(inserts, key=lambda p: -p[0]):
        text = text[:offset] + token + text[offset:]
    return text


@dataclass
class TrainConfig:
    model_name: str = "bert-base-cased"
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    max_length: int = 160
    warmup_ratio: float = 0.1
    seed: int = 13


class MarkerRelationClassifier:
    """Fine-tunes a BERT encoder over marker positions.

    Training is deliberately written out rather than delegated to `Trainer`: the
    pooling step reads the marker token hidden states, which is the part worth
    being able to see.
    """

    def __init__(self, labels: Sequence[str], config: TrainConfig | None = None) -> None:
        self.labels = list(labels)
        self.label_to_id = {lab: i for i, lab in enumerate(self.labels)}
        self.config = config or TrainConfig()
        self._model = None
        self._tokenizer = None

    def _build(self):
        import torch.nn as nn
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
        encoder = AutoModel.from_pretrained(self.config.model_name)
        encoder.resize_token_embeddings(len(tokenizer))

        hidden = encoder.config.hidden_size

        class MarkerHead(nn.Module):
            """Concatenates the [E1] and [E2] hidden states, then classifies.

            Concatenation rather than mean-pooling keeps the arguments ordered:
            `serves(Airport, City)` and `serves(City, Airport)` must not encode
            to the same vector, and averaging would make them identical.
            """

            def __init__(self, encoder, hidden: int, n_labels: int) -> None:
                super().__init__()
                self.encoder = encoder
                self.dropout = nn.Dropout(0.1)
                self.classifier = nn.Linear(hidden * 2, n_labels)

            def forward(self, input_ids, attention_mask, head_pos, tail_pos):
                import torch

                states = self.encoder(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state
                rows = torch.arange(states.size(0), device=states.device)
                pooled = torch.cat([states[rows, head_pos], states[rows, tail_pos]], dim=-1)
                return self.classifier(self.dropout(pooled))

        self._tokenizer = tokenizer
        self._model = MarkerHead(encoder, hidden, len(self.labels))
        return self._model, self._tokenizer

    def _encode(self, examples: Sequence[RelationExample]):
        import torch

        tokenizer = self._tokenizer
        texts = [mark_entities(ex) for ex in examples]
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )

        head_id = tokenizer.convert_tokens_to_ids(HEAD_START)
        tail_id = tokenizer.convert_tokens_to_ids(TAIL_START)

        def first_position(row, token_id):
            hits = (row == token_id).nonzero(as_tuple=True)[0]
            # Truncation can cut a marker off entirely; fall back to [CLS]
            # rather than crashing on a long sentence.
            return int(hits[0]) if len(hits) else 0

        head_pos = torch.tensor([first_position(r, head_id) for r in batch["input_ids"]])
        tail_pos = torch.tensor([first_position(r, tail_id) for r in batch["input_ids"]])
        return batch, head_pos, tail_pos

    def fit(self, examples: Sequence[RelationExample]) -> "MarkerRelationClassifier":
        import torch
        from torch.utils.data import DataLoader
        from transformers import get_linear_schedule_with_warmup

        torch.manual_seed(self.config.seed)
        model, _ = self._build()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).train()

        indices = list(range(len(examples)))
        loader = DataLoader(indices, batch_size=self.config.batch_size, shuffle=True)
        optimiser = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)
        total = len(loader) * self.config.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimiser, int(total * self.config.warmup_ratio), total
        )
        loss_fn = torch.nn.CrossEntropyLoss()

        for epoch in range(self.config.epochs):
            running = 0.0
            for batch_idx in loader:
                chunk = [examples[int(i)] for i in batch_idx]
                encoded, head_pos, tail_pos = self._encode(chunk)
                targets = torch.tensor([self.label_to_id[ex.relation] for ex in chunk])

                logits = model(
                    encoded["input_ids"].to(device),
                    encoded["attention_mask"].to(device),
                    head_pos.to(device),
                    tail_pos.to(device),
                )
                loss = loss_fn(logits, targets.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
                optimiser.zero_grad()
                running += float(loss)
            print(f"epoch {epoch + 1}/{self.config.epochs}  loss {running / len(loader):.4f}")
        return self

    def predict(self, examples: Sequence[RelationExample]) -> list[str]:
        import torch

        model = self._model
        device = next(model.parameters()).device
        model.eval()

        out: list[str] = []
        with torch.no_grad():
            for start in range(0, len(examples), self.config.batch_size):
                chunk = examples[start : start + self.config.batch_size]
                encoded, head_pos, tail_pos = self._encode(chunk)
                logits = model(
                    encoded["input_ids"].to(device),
                    encoded["attention_mask"].to(device),
                    head_pos.to(device),
                    tail_pos.to(device),
                )
                out.extend(self.labels[int(i)] for i in logits.argmax(dim=-1))
        return out

    def save(self, directory: str | Path) -> None:
        import json

        import torch

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), directory / "model.pt")
        self._tokenizer.save_pretrained(directory)
        (directory / "labels.json").write_text(json.dumps(self.labels), encoding="utf-8")
