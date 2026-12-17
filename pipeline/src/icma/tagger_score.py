"""Score word-tagger predictions against the test labels, beside hadith-kg's own matn span.

Two views. Over all five labels: the share of words labelled right and of entries labelled right
throughout. Over the matn alone, the question hadith-kg's span answers: precision and recall of
matn words, and the share of entries whose matn words are exactly right.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from icma.segments import LABELS, words
from icma.sources.hadith_kg import HadithKgReader

Labels = Mapping[int, Sequence[str]]  # hadith id -> one label per word


@dataclass(frozen=True, slots=True)
class Score:
    words_right: float | None  # None when the system gives only a matn span
    entries_right: float | None
    matn_precision: float
    matn_recall: float
    matn_exact: float
    per_label_f1: dict[str, float | None]


def read_labels(path: Path) -> dict[int, list[str]]:
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return {int(r["hadith_id"]): list(r["labels"]) for r in rows}


def hadith_kg_matn(db: Path, ids: Sequence[int]) -> dict[int, set[int]]:
    """Word indices inside hadith-kg's matn span, per entry."""
    found: dict[int, set[int]] = {}
    for h in HadithKgReader(db).load_hadiths(sorted(ids)):
        span = h.matn_span
        inside = {
            w.index
            for w in words(h.text_ar)
            if span is not None and w.span.start >= span.start and w.span.end <= span.end
        }
        found[h.id] = inside
    return found


def score(reference: Labels, predicted: Labels) -> Score:
    pairs = [(reference[h], predicted[h]) for h in reference]
    total = sum(len(r) for r, _ in pairs)
    right = sum(a == b for r, p in pairs for a, b in zip(r, p, strict=True))
    matn = score_matn(reference, {h: _matn(p) for h, p in predicted.items()})
    return Score(
        words_right=right / total,
        entries_right=sum(list(r) == list(p) for r, p in pairs) / len(pairs),
        matn_precision=matn.matn_precision,
        matn_recall=matn.matn_recall,
        matn_exact=matn.matn_exact,
        per_label_f1=_per_label_f1(pairs),
    )


def score_matn(reference: Labels, predicted_matn: Mapping[int, set[int]]) -> Score:
    tp = fp = fn = exact = 0
    for h, ref in reference.items():
        gold, got = _matn(ref), predicted_matn[h]
        tp, fp, fn = tp + len(gold & got), fp + len(got - gold), fn + len(gold - got)
        exact += gold == got
    return Score(None, None, tp / max(tp + fp, 1), tp / max(tp + fn, 1), exact / len(reference), {})


def _matn(labels: Sequence[str]) -> set[int]:
    return {i for i, label in enumerate(labels) if label == "matn"}


def _per_label_f1(
    pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> dict[str, float | None]:
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for ref, pred in pairs:
        for a, b in zip(ref, pred, strict=True):
            if a == b:
                tp[a] += 1
            else:
                fp[b] += 1
                fn[a] += 1
    return {label: _f1(tp[label], fp[label], fn[label]) for label in LABELS}


def _f1(tp: int, fp: int, fn: int) -> float | None:
    """None when the label occurs in neither the reference nor the prediction."""
    return None if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def report(db: Path, test: Path, prediction_files: Sequence[Path]) -> str:
    reference = read_labels(test)
    rows = [("hadith-kg span", score_matn(reference, hadith_kg_matn(db, list(reference))))]
    rows += [
        (path.parent.name or path.stem, score(reference, read_labels(path)))
        for path in prediction_files
    ]
    lines = [
        f"{len(reference)} test entries",
        f"{'system':24} {'words':>6} {'entries':>8} {'matn P':>7} {'matn R':>7} {'matn exact':>10}",
    ]
    for name, s in rows:
        lines.append(
            f"{name:24} {_pct(s.words_right):>6} {_pct(s.entries_right):>8} "
            f"{_pct(s.matn_precision):>7} {_pct(s.matn_recall):>7} {_pct(s.matn_exact):>10}"
        )
    for name, s in rows[1:]:
        f1 = "  ".join(f"{label} {_pct(v)}" for label, v in s.per_label_f1.items())
        lines.append(f"F1 by label, {name}: {f1}")
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"
