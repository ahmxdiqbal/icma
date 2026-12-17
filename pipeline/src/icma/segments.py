"""Word labels for hadith entries (docs/segment-labels.md): chain, link, matn, formula, comment.

A labelled entry is stored as segments, each `[first word, label]` in order; a segment runs up to
the next one's first word. Words are those of the normalized text, so each label maps back to exact
characters in the source.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from icma.arabic import is_diacritic, normalize_with_offsets
from icma.models import Chain, GapLink, Hadith, NarratorLink, Span

Label = Literal["chain", "link", "matn", "formula", "comment"]
LABELS: tuple[str, ...] = get_args(Label)
_WORDS_PER_LINE = 12


@dataclass(frozen=True, slots=True)
class Word:
    index: int
    text: str  # normalized
    span: Span  # in the source text, with the last letter's diacritics


@dataclass(frozen=True, slots=True)
class Segment:
    label: str
    first: int  # word index
    last: int  # inclusive


def words(text_ar: str) -> list[Word]:
    """The entry's words, numbered over its normalized text."""
    norm, offsets = normalize_with_offsets(text_ar)
    found: list[Word] = []
    for m in re.finditer(r"[^ ]+", norm):
        end = offsets[m.end() - 1] + 1
        while end < len(text_ar) and is_diacritic(text_ar[end]):
            end += 1
        found.append(Word(len(found), m.group(), Span(offsets[m.start()], end)))
    return found


def check(starts: Sequence[Sequence[object]], word_count: int) -> list[str]:
    """Problems with a stored segment list; empty when it tiles the entry."""
    if word_count == 0:
        return ["the entry has no words"]
    if not starts:
        return ["no segments"]
    problems: list[str] = []
    previous: tuple[int, str] | None = None
    for item in starts:
        if len(item) != 2 or not isinstance(item[0], int) or not isinstance(item[1], str):
            problems.append(f"segment {list(item)!r} is not [first word, label]")
            continue
        first, label = item[0], item[1]
        if label not in LABELS:
            problems.append(f"segment at word {first}: unknown label {label!r}")
        if not 0 <= first < word_count:
            problems.append(f"segment at word {first}: outside words 0 to {word_count - 1}")
        if previous is None and first != 0:
            problems.append("the first segment must start at word 0")
        if previous is not None and first <= previous[0]:
            problems.append(f"segment at word {first} does not come after word {previous[0]}")
        if previous is not None and label == previous[1]:
            problems.append(f"segments at words {previous[0]} and {first} have the same label")
        previous = (first, label)
    return problems


def segments(starts: Sequence[Sequence[object]], word_count: int) -> list[Segment]:
    """Segments with their last words; `starts` must pass `check`."""
    firsts = [int(str(item[0])) for item in starts] + [word_count]
    return [Segment(str(item[1]), firsts[k], firsts[k + 1] - 1) for k, item in enumerate(starts)]


def from_labels(labels: Sequence[str]) -> list[Segment]:
    """Segments from one label per word: each run of equal labels is one segment."""
    starts = [[i, label] for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]
    return segments(starts, len(labels))


def render(hadith: Hadith, chains: Sequence[Chain], names: Mapping[int, str], title: str) -> str:
    """One entry as a labeller sees it: the source text, its numbered words, and its chains."""
    numbered = [f"{w.index}:{w.text}" for w in words(hadith.text_ar)]
    lines = [
        " ".join(numbered[i : i + _WORDS_PER_LINE])
        for i in range(0, len(numbered), _WORDS_PER_LINE)
    ]
    chain_lines = [f"chain {c.id}: {_chain_names(c, names)}" for c in chains]
    return "\n".join(
        [
            f"### hadith {hadith.id}  ({title} #{hadith.number_in_book}), {len(numbered)} words",
            "TEXT:",
            hadith.text_ar,
            "WORDS:",
            *lines,
            "CHAINS (collector first, then his teacher, back to the earliest narrator):",
            *chain_lines,
        ]
    )


def _chain_names(chain: Chain, names: Mapping[int, str]) -> str:
    parts = [
        names.get(link.narrator_id, f"#{link.narrator_id}")
        if isinstance(link, NarratorLink)
        else f"<{link.gap.value}>"
        for link in reversed(chain.links)
        if isinstance(link, NarratorLink | GapLink)
    ]
    return " ← ".join(parts)
