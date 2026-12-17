"""Validate a batch file of word labels and print each entry's segments for the labeller to read."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from icma.segments import Segment, Word, check, segments, words
from icma.sources.hadith_kg import HadithKgReader

_SHOW = 8  # words shown at each end of a long segment


def check_file(
    path: Path, reader: HadithKgReader, batches: Mapping[str, list[int]], quiet: bool
) -> int:
    """Print problems (and, unless quiet, every segment); return how many problems there are."""
    labels = json.loads(path.read_text(encoding="utf-8"))
    entries: list[dict[str, object]] = labels.get("entries", [])
    ids = [int(str(e["hadith_id"])) for e in entries]
    problems = _batch_problems(labels.get("batch"), ids, batches)
    tradition = reader.load_entries(ids) if ids else None
    hadiths = {h.id: h for h in tradition.hadiths} if tradition else {}
    chain_counts = Counter(c.hadith_id for c in tradition.chains) if tradition else Counter()
    for entry, hid in zip(entries, ids, strict=True):
        hadith = hadiths.get(hid)
        if hadith is None:
            problems.append(f"hadith {hid}: not in the dataset")
            continue
        entry_words = words(hadith.text_ar)
        starts = entry.get("segments", [])
        assert isinstance(starts, list)
        errors = check(starts, len(entry_words))
        problems += [f"hadith {hid}: {e}" for e in errors]
        if errors:
            continue
        found = segments(starts, len(entry_words))
        for warning in _warnings(found, chain_counts[hid]):
            print(f"warning: hadith {hid}: {warning}")
        if not quiet:
            _print_entry(hid, found, entry_words, str(entry.get("note", "")))
    print("\n".join(problems) if problems else f"OK: {len(entries)} entries in {path.name} valid")
    return len(problems)


def _batch_problems(
    batch: object, ids: Sequence[int], batches: Mapping[str, list[int]]
) -> list[str]:
    if not batches or not isinstance(batch, str):
        return []
    expected = set(batches.get(batch, []))
    counts = Counter(ids)
    return (
        [f"hadith {i}: labelled {n} times" for i, n in sorted(counts.items()) if n > 1]
        + [f"hadith {i}: not in {batch}" for i in sorted(set(ids) - expected)]
        + [f"hadith {i}: in {batch} but not labelled" for i in sorted(expected - set(ids))]
    )


def _warnings(found: Sequence[Segment], chain_count: int) -> list[str]:
    labels = {s.label for s in found}
    warnings = []
    if chain_count and "chain" not in labels:
        warnings.append("the dataset lists chains but no word is labelled chain")
    if not labels & {"matn", "formula"}:
        warnings.append("no word is labelled matn or formula")
    return warnings


def _print_entry(
    hid: int, found: Sequence[Segment], entry_words: Sequence[Word], note: str
) -> None:
    print(f"== hadith {hid}" + (f"  NOTE: {note}" if note else ""))
    for s in found:
        texts = [w.text for w in entry_words[s.first : s.last + 1]]
        shown = " ".join(texts)
        if len(texts) > 2 * _SHOW:
            shown = " ".join(texts[:_SHOW]) + " ... " + " ".join(texts[-_SHOW:])
        print(f"  {s.first:>4}-{s.last:<4} {s.label:8} {shown}")
