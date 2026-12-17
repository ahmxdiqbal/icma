"""Write the word tagger's data files (JSON lines): test and training sets from Claude's labels,
and silver examples from hadith-kg, keeping the test set's meaning groups and the gold sets'
meaning groups out of training."""

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from icma.segment_sample import Candidate, candidates, held_out
from icma.segments import check, words
from icma.sources.hadith_kg import HadithKgReader
from icma.tagger_data import Example, example, labels_from_segments, silver_labels

_CHUNK = 5000
Labelled = Mapping[int, tuple[str, list[list[object]]]]  # hadith id -> (batch, segments)


def read_labels(label_files: Iterable[Path]) -> dict[int, tuple[str, list[list[object]]]]:
    found: dict[int, tuple[str, list[list[object]]]] = {}
    for path in label_files:
        batch = json.loads(path.read_text(encoding="utf-8"))
        for entry in batch["entries"]:
            found[int(entry["hadith_id"])] = (str(batch["batch"]), entry["segments"])
    return found


def claude_examples(
    reader: HadithKgReader, labelled: Labelled, pool: Mapping[int, Candidate]
) -> list[Example]:
    hadiths = reader.load_hadiths(sorted(labelled))
    examples: list[Example] = []
    for h in hadiths:
        starts = labelled[h.id][1]
        count = len(words(h.text_ar))
        if problems := check(starts, count):
            raise ValueError(f"hadith {h.id}: {problems[0]}")
        labels = labels_from_segments(starts, count)
        examples.append(example(h, pool[h.id].group_id, "claude", labels))
    return examples


def silver_examples(
    reader: HadithKgReader, pool: Sequence[Candidate], skip_ids: set[int], skip_groups: set[int]
) -> Iterator[Example]:
    kept = [c for c in pool if c.hadith_id not in skip_ids and c.group_id not in skip_groups]
    groups = {c.hadith_id: c.group_id for c in kept}
    for k in range(0, len(kept), _CHUNK):
        for h in reader.load_hadiths([c.hadith_id for c in kept[k : k + _CHUNK]]):
            labels = silver_labels(h)
            if labels is not None:
                yield example(h, groups[h.id], "silver", labels)


def write_jsonl(path: Path, examples: Iterable[Example]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as out:
        for ex in examples:
            out.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
            count += 1
    return count


def export(
    db: Path,
    label_files: Sequence[Path],
    test_batches: set[str],
    gold_files: Sequence[Path],
    out_dir: Path,
    with_silver: bool = True,
) -> dict[str, int]:
    """Write test.jsonl, claude-train.jsonl and silver.jsonl; return how many each holds."""
    pool = {c.hadith_id: c for c in candidates(db)}
    labelled = read_labels(label_files)
    test = {h: v for h, v in labelled.items() if v[0] in test_batches}
    _, gold_groups = held_out(gold_files, db)
    skip_groups = {pool[h].group_id for h in test} | gold_groups
    train = {
        h: v for h, v in labelled.items() if h not in test and pool[h].group_id not in skip_groups
    }
    reader = HadithKgReader(db)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "test": write_jsonl(out_dir / "test.jsonl", claude_examples(reader, test, pool)),
        "claude-train": write_jsonl(
            out_dir / "claude-train.jsonl", claude_examples(reader, train, pool)
        ),
        "claude-dropped-for-overlap": len(labelled) - len(test) - len(train),
    }
    if not with_silver:
        return counts
    silver = silver_examples(reader, list(pool.values()), set(labelled), skip_groups)
    counts["silver"] = write_jsonl(out_dir / "silver.jsonl", silver)
    return counts
