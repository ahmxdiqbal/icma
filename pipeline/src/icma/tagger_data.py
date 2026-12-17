"""Training examples for the word tagger (docs/segment-labels.md).

An example holds an entry's tokens: its words, with vowel marks removed and letters as written,
plus the punctuation and symbols between words (such as ، : ﷺ) as extra tokens that carry no
label, since they often mark where a matn starts. Labels come from Claude's word labels or, as
silver labels, from hadith-kg's matn span and marked narrator names on entries where those are
unambiguous.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from icma.analysis.wording_vocab import words as word_set
from icma.arabic import is_diacritic
from icma.models import Hadith, Span
from icma.segments import Word, segments, words

# Normalized words that may stand between the last narrator's name and the matn (label `link`).
_LINK_WORDS = word_set(
    "عن ان انه انها قال قالت يقول تقول سمعت سمعنا سمع رسول الله النبي نبي صلي عليه وسلم "
    "يرفعه رفعه يبلغ به"
)
# Blessings right after the last narrator stay `chain` (docs/segment-labels.md).
_BLESSING = word_set("رضي الله عنه عنها عنهما عنهم")
# The only words allowed between two names, so that no story hides inside the chain part; the
# most common words outside marked names in a 20,000-entry sample, story words left out.
_BETWEEN_NAMES = word_set(
    "عن حدثنا قال ثنا اخبرنا نا انا حدثني قالا ان انبا سمعت اخبرني ح انبانا بن وحدثنا "
    "واخبرنا انه قالوا سمع يحدث يقول وقال قثنا ابنا حدثه وانا وثنا اخبره قالت وحدثني عنه "
    "رضي الله عنها عنهما اخبرناه حدثناه حدثتني وعن جميعا كلاهما اخبرتنا ونا وانبا ثني يعني "
    "هو رحمه اخبرهم واخبرني حدثهم مولي ابن ابو ابي عبد قراءه عليه اسمع املاء"
)
# Words that mean a formula or a second wording sits before the matn; such entries are skipped.
_FORMULA_WORDS = word_set("لفظ اللفظ واللفظ لفظه بمثله مثله نحوه بنحوه بمعناه معناه")
_MIN_MATN_WORDS = 3


@dataclass(frozen=True, slots=True)
class Example:
    hadith_id: int
    book_id: int
    group_id: int | None
    source: str  # "claude" or "silver"
    tokens: tuple[str, ...]
    word_at: tuple[int, ...]  # token index of each word
    labels: tuple[str, ...]  # one per word; empty when the example is only to be predicted


def tokens(text_ar: str, found: Sequence[Word]) -> tuple[list[str], list[int]]:
    """The model's tokens for an entry and the token index of each of its words."""
    toks: list[str] = []
    word_at: list[int] = []
    previous_end = 0
    for w in found:
        toks.extend(_marks(text_ar[previous_end : w.span.start]))
        word_at.append(len(toks))
        toks.append(_plain(text_ar[w.span.start : w.span.end]))
        previous_end = w.span.end
    toks.extend(_marks(text_ar[previous_end:]))
    return toks, word_at


def _plain(text: str) -> str:
    return "".join(ch for ch in text if not is_diacritic(ch))


def _marks(between: str) -> list[str]:
    cleaned = _plain(between)
    cleaned = cleaned.replace("\ufdfa", " صلى الله عليه وسلم ")
    cleaned = cleaned.replace("\ufdfb", " جل جلاله ")
    return cleaned.split()


def example(hadith: Hadith, group_id: int | None, source: str, labels: Sequence[str]) -> Example:
    toks, word_at = tokens(hadith.text_ar, words(hadith.text_ar))
    if labels and len(labels) != len(word_at):
        raise ValueError(f"hadith {hadith.id}: {len(labels)} labels for {len(word_at)} words")
    return Example(
        hadith.id, hadith.book_id, group_id, source, tuple(toks), tuple(word_at), tuple(labels)
    )


def labels_from_segments(starts: Sequence[Sequence[object]], word_count: int) -> list[str]:
    """Per-word labels from a stored segment list that passes `segments.check`."""
    found: list[str] = []
    for s in segments(starts, word_count):
        found.extend([s.label] * (s.last - s.first + 1))
    return found


def silver_labels(hadith: Hadith) -> list[str] | None:
    """Labels from hadith-kg's matn span and names, or None unless the entry is unambiguous:
    chains and link before the span, the matn to the end of the entry, and only link words
    between the last name and the matn."""
    span = hadith.matn_span
    found = words(hadith.text_ar)
    if span is None or not found:
        return None
    first = _first_matn_word(found, span)
    if first is None or first == 0 or len(found) - first < _MIN_MATN_WORDS:
        return None
    before = found[:first]
    names = [m.span for m in hadith.mentions if m.span.end <= span.start]
    if not names or any(w.text in _FORMULA_WORDS for w in before):
        return None
    last_name = max(w.index for w in before if w.span.start < max(s.end for s in names))
    if not _only_chain_words(before[: last_name + 1], names):
        return None
    chain_end = _after_blessing(before, last_name + 1)
    if any(w.text not in _LINK_WORDS for w in before[chain_end:]):
        return None
    first = _opening_word(hadith.text_ar, found, chain_end, first)
    link = first - chain_end
    return ["chain"] * chain_end + ["link"] * link + ["matn"] * (len(found) - first)


def _only_chain_words(chain_part: Sequence[Word], names: Sequence[Span]) -> bool:
    return all(
        w.text in _BETWEEN_NAMES or any(s.start <= w.span.start < s.end for s in names)
        for w in chain_part
    )


def _opening_word(text_ar: str, found: Sequence[Word], chain_end: int, first: int) -> int:
    """hadith-kg's span often drops a matn's opening word: إن, إنه or إنما starting speech, or
    a bare أن starting a story ("أن رجلا ..."). Such a word just before the span starts the
    matn; أنه or أنها after the Prophet's name stays in the link."""
    if first <= chain_end:
        return first
    previous = found[first - 1]
    written = _plain(text_ar[previous.span.start : previous.span.end])
    return first - 1 if written.startswith("إ") or previous.text == "ان" else first


def _first_matn_word(found: Sequence[Word], span: Span) -> int | None:
    """Index of the span's first word when the span covers whole words to the entry's end."""
    first = next((w.index for w in found if w.span.end > span.start), None)
    if first is None or found[first].span.start < span.start:
        return None
    return first if found[-1].span.end <= span.end else None


def _after_blessing(before: Sequence[Word], start: int) -> int:
    """First index after any blessing words that follow the last name."""
    end = start
    while end < len(before) and before[end].text in _BLESSING:
        end += 1
    return end
