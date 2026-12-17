"""Label the words of hadith entries with a trained tagger and print each entry as segments.

    python label.py --model ../data/tagger/runs/NAME --text "حدثنا ..."
    python label.py --model ../data/tagger/runs/NAME --db ../data/raw/hadith-kg/hadith-kg.db \
        --ids 10236 5704

The text is read the same way as by `icma.cli tagger-data`, so this needs the pipeline package in
this environment: `.venv/bin/pip install --no-deps -e ../pipeline`.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from icma.segments import Word, from_labels, words
from icma.sources.hadith_kg import HadithKgReader
from icma.tagger_data import tokens

from tagger import Entry, label

TEXT_ID = 0  # the id given to text passed with --text


def entry(hadith_id: int, text_ar: str) -> tuple[Entry, list[Word]]:
    """An entry to label, with the words its labels refer to."""
    found = words(text_ar)
    toks, word_at = tokens(text_ar, found)
    return Entry(hadith_id, toks, word_at, []), found


def render(text_ar: str, found: Sequence[Word], labels: Sequence[str]) -> str:
    """One line per segment: its label, then the source text from its first word up to the next
    segment's, so the marks between words (، : ﷺ) are kept."""
    lines: list[str] = []
    for s in from_labels(labels):
        end = found[s.last + 1].span.start if s.last + 1 < len(found) else len(text_ar)
        lines.append(f"{s.label:<8} {text_ar[found[s.first].span.start : end].strip()}")
    return "\n".join(lines)


def _texts(args: argparse.Namespace) -> dict[int, str]:
    if args.text is not None:
        return {TEXT_ID: args.text}
    reader = HadithKgReader(args.db)
    try:
        texts = {h.id: h.text_ar for h in reader.load_hadiths(args.ids)}
    finally:
        reader.close()
    missing = sorted(set(args.ids) - set(texts))
    if missing:
        raise SystemExit(f"not in hadith-kg: {missing}")
    return texts


def main(args: argparse.Namespace) -> None:
    texts = _texts(args)
    prepared = {hadith_id: entry(hadith_id, text) for hadith_id, text in texts.items()}
    empty = [hadith_id for hadith_id, (_, found) in prepared.items() if not found]
    if empty:
        raise SystemExit(f"no Arabic words in {empty}")
    predicted = label(args.model, [e for e, _ in prepared.values()], args.batch_size)
    for hadith_id, (_, found) in prepared.items():
        print(f"hadith {hadith_id}\n{render(texts[hadith_id], found, predicted[hadith_id])}\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a saved run directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="the Arabic text of one entry")
    source.add_argument("--ids", type=int, nargs="+", help="hadith-kg entry ids; needs --db")
    parser.add_argument("--db", type=Path, help="the hadith-kg SQLite file")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser


if __name__ == "__main__":
    parser = _parser()
    parsed = parser.parse_args()
    if parsed.ids is not None and parsed.db is None:
        parser.error("--ids needs --db")
    main(parsed)
