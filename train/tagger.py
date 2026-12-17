"""Fine-tune an Arabic encoder to label every word of a hadith entry: chain, link, matn, formula or
comment (docs/segment-labels.md). Data files are JSON lines from `icma.cli tagger-data`.

    python tagger.py train --model CAMeL-Lab/bert-base-arabic-camelbert-ca \
        --data silver.jsonl claude-train.jsonl --out runs/a --epochs 2
    python tagger.py predict --model runs/a --data test.jsonl --out runs/a/test-predictions.jsonl

Entries longer than the encoder's 512 pieces are read in overlapping windows; each word takes its
label from the window in which it sits farthest from an edge.
"""

import argparse
import json
import math
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

LABELS = ("chain", "link", "matn", "formula", "comment")
LABEL_ID = {label: i for i, label in enumerate(LABELS)}
IGNORE = -100
MAX_PIECES = 510  # 512 less the two special pieces
STRIDE = 384  # window step in pieces; consecutive windows overlap by 126 pieces


@dataclass(frozen=True, slots=True)
class Entry:
    hadith_id: int
    tokens: list[str]
    word_at: list[int]
    labels: list[str]


@dataclass(frozen=True, slots=True)
class Window:
    hadith_id: int
    piece_ids: list[int]  # without special pieces
    targets: list[int]  # label id on each word's first piece, IGNORE elsewhere
    words: list[int]  # word index on each word's first piece, -1 elsewhere


def read_entries(paths: Sequence[Path]) -> list[Entry]:
    entries: list[Entry] = []
    for path in paths:
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                d = json.loads(line)
                entries.append(Entry(d["hadith_id"], d["tokens"], d["word_at"], d["labels"]))
    return entries


def encode(entries: Sequence[Entry], tokenizer: PreTrainedTokenizerBase) -> list[Window]:
    windows: list[Window] = []
    for start in range(0, len(entries), 1000):
        chunk = entries[start : start + 1000]
        enc = tokenizer(
            [e.tokens for e in chunk],
            is_split_into_words=True,
            add_special_tokens=False,
        )
        for i, entry in enumerate(chunk):
            windows.extend(_windows(entry, enc["input_ids"][i], enc.word_ids(i)))
    return windows


def _windows(entry: Entry, piece_ids: list[int], token_of: list[int | None]) -> list[Window]:
    word_of_token = {t: w for w, t in enumerate(entry.word_at)}
    targets, words, previous = [], [], None
    for token in token_of:
        word = word_of_token.get(token) if token is not None and token != previous else None
        words.append(-1 if word is None else word)
        has_label = word is not None and bool(entry.labels)
        targets.append(LABEL_ID[entry.labels[word]] if has_label and word is not None else IGNORE)
        previous = token
    starts = range(0, max(len(piece_ids) - MAX_PIECES, 0) + STRIDE, STRIDE)
    return [
        Window(
            entry.hadith_id,
            piece_ids[s : s + MAX_PIECES],
            targets[s : s + MAX_PIECES],
            words[s : s + MAX_PIECES],
        )
        for s in starts
        if s == 0 or s + MAX_PIECES - STRIDE < len(piece_ids)
    ]


def batches(
    windows: Sequence[Window],
    size: int,
    tokenizer: PreTrainedTokenizerBase,
    shuffle: bool,
    seed: int,
) -> Iterator[tuple[list[Window], dict[str, torch.Tensor]]]:
    order = list(range(len(windows)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for k in range(0, len(order), size):
        group = [windows[i] for i in order[k : k + size]]
        yield group, _collate(group, tokenizer)


def _collate(
    group: Sequence[Window], tokenizer: PreTrainedTokenizerBase
) -> dict[str, torch.Tensor]:
    width = max(len(w.piece_ids) for w in group) + 2
    pad = int(tokenizer.pad_token_id)
    ids, mask, labels = [], [], []
    for w in group:
        row = [int(tokenizer.cls_token_id), *w.piece_ids, int(tokenizer.sep_token_id)]
        fill = width - len(row)
        ids.append(row + [pad] * fill)
        mask.append([1] * len(row) + [0] * fill)
        labels.append([IGNORE, *w.targets, IGNORE] + [IGNORE] * fill)
    return {
        "input_ids": torch.tensor(ids),
        "attention_mask": torch.tensor(mask),
        "labels": torch.tensor(labels),
    }


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_ID,
    )
    dev = device()
    model.to(dev)
    entries = read_entries(args.data)
    if args.limit:
        entries = random.Random(args.seed).sample(entries, min(args.limit, len(entries)))
    windows = encode(entries, tokenizer)
    steps = args.epochs * math.ceil(len(windows) / args.batch_size)
    print(
        f"{len(entries)} entries, {len(windows)} windows, {steps} steps on {dev}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(0.06 * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(steps - warmup, 1))),
    )
    _fit(model, windows, tokenizer, optimizer, schedule, args, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved {args.out}", flush=True)


def _fit(
    model: PreTrainedModel,
    windows: Sequence[Window],
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    args: argparse.Namespace,
    dev: torch.device,
) -> None:
    model.train()
    step, started = 0, time.time()
    running = torch.zeros((), device=dev)  # summed on the device so a step needs no sync
    use_bf16 = dev.type == "cuda"
    for epoch in range(args.epochs):
        for _, batch in batches(windows, args.batch_size, tokenizer, True, args.seed + epoch):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            running += loss.detach()
            if step % args.log_every == 0:
                rate = step / (time.time() - started)
                print(
                    f"epoch {epoch} step {step} loss {float(running) / args.log_every:.4f} "
                    f"({rate:.1f} steps/s)",
                    flush=True,
                )
                running.zero_()


def predict(args: argparse.Namespace) -> None:
    _write_predictions(args.out, label(args.model, read_entries(args.data), args.batch_size))


@torch.no_grad()
def label(model_path: str, entries: Sequence[Entry], batch_size: int) -> dict[int, list[str]]:
    """The predicted label of each word, by hadith id."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    dev = device()
    model.to(dev).eval()
    best: dict[tuple[int, int], tuple[int, int]] = {}  # (hadith, word) -> (distance to edge, label)
    for group, batch in batches(encode(entries, tokenizer), batch_size, tokenizer, False, 0):
        logits = model(**{k: v.to(dev) for k, v in batch.items() if k != "labels"}).logits
        for w, row in zip(group, logits.argmax(-1).cpu().tolist(), strict=True):
            _choose(best, w, row)
    return {
        e.hadith_id: [LABELS[best[(e.hadith_id, i)][1]] for i in range(len(e.word_at))]
        for e in entries
    }


def _choose(best: dict[tuple[int, int], tuple[int, int]], window: Window, row: list[int]) -> None:
    """Keep, for each word, the label from the window in which it sits farthest from an edge.
    `row` holds one label id per piece, with the leading special piece."""
    for pos, word in enumerate(window.words):
        if word < 0:
            continue
        edge = min(pos, len(window.words) - 1 - pos)
        key = (window.hadith_id, word)
        if key not in best or edge > best[key][0]:
            best[key] = (edge, row[pos + 1])


def _write_predictions(out: Path, predicted: Mapping[int, list[str]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for hadith_id, labels in predicted.items():
            f.write(json.dumps({"hadith_id": hadith_id, "labels": labels}) + "\n")
    print(f"wrote {out}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="Hugging Face id or a saved run directory")
        p.add_argument("--data", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--batch-size", type=int, default=16)
    t = sub.choices["train"]
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--seed", type=int, default=20261108)
    t.add_argument("--limit", type=int, default=0, help="use a random subset of this many entries")
    t.add_argument("--log-every", type=int, default=50)
    return parser


if __name__ == "__main__":
    parsed = _parser().parse_args()
    train(parsed) if parsed.command == "train" else predict(parsed)
