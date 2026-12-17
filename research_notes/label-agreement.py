"""Agreement between the test labels and a second blind labelling, with a tagger run beside both.

Run from pipeline/ with its .venv:
    .venv/bin/python ../research_notes/label-agreement.py \
        ../data/tagger/runs/rulings2-claude/test-predictions.jsonl \
        ../data/labels/agreement-2026-11-08/labels-*.json
"""

import json
import sys
from collections.abc import Iterable
from pathlib import Path

from icma.segments import words
from icma.sources.hadith_kg import HadithKgReader
from icma.tagger_data import labels_from_segments

ROOT = Path(__file__).resolve().parents[1]
Labels = list[str]


def batch_segments(paths: Iterable[Path]) -> dict[int, list[list[object]]]:
    """Segments by hadith id from label batch files."""
    found: dict[int, list[list[object]]] = {}
    for path in paths:
        for entry in json.loads(path.read_text(encoding="utf-8"))["entries"]:
            found[int(entry["hadith_id"])] = entry["segments"]
    return found


def predictions(path: Path, ids: set[int]) -> dict[int, Labels]:
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return {int(r["hadith_id"]): r["labels"] for r in rows if int(r["hadith_id"]) in ids}


def matn(labels: Labels) -> set[int]:
    return {i for i, label in enumerate(labels) if label == "matn"}


def compare(a: dict[int, Labels], b: dict[int, Labels], name: str) -> set[int]:
    """Print word, entry and matn agreement; return the ids whose matn agrees."""
    ids = sorted(a)
    same_words = sum(sum(x == y for x, y in zip(a[h], b[h], strict=True)) for h in ids)
    all_words = sum(len(a[h]) for h in ids)
    entries = sum(a[h] == b[h] for h in ids)
    agree = {h for h in ids if matn(a[h]) == matn(b[h])}
    print(
        f"{name:34} words {100 * same_words / all_words:.1f}  "
        f"entries {100 * entries / len(ids):.1f}  matn exact {100 * len(agree) / len(ids):.1f}"
    )
    return agree


def main(run: Path, second_paths: list[Path]) -> None:
    second_segments = batch_segments(second_paths)
    ids = set(second_segments)
    first_segments = {
        h: s
        for h, s in batch_segments(sorted((ROOT / "labels/segments").glob("batch-*.json"))).items()
        if h in ids
    }
    reader = HadithKgReader(ROOT / "data/raw/hadith-kg/hadith-kg.db")
    counts = {h.id: len(words(h.text_ar)) for h in reader.load_hadiths(sorted(ids))}
    first = {h: labels_from_segments(first_segments[h], counts[h]) for h in ids}
    second = {h: labels_from_segments(second_segments[h], counts[h]) for h in ids}
    tagger = predictions(run, ids)
    print(f"{len(ids)} entries")
    agree = compare(first, second, "first labels vs second labels")
    compare(tagger, first, "tagger vs first labels")
    compare(tagger, second, "tagger vs second labels")
    clear = sorted(agree)
    wrong = [h for h in clear if matn(tagger[h]) != matn(first[h])]
    print(
        f"where both labellings agree on the matn ({len(clear)}): tagger matn exact "
        f"{100 * (len(clear) - len(wrong)) / len(clear):.1f}"
    )
    print("matn disagreements:", sorted(ids - agree))
    print("tagger wrong where both agree:", wrong)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
