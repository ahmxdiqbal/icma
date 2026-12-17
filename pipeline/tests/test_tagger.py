import pytest

from icma.models import Hadith, HadithType, Mention, Span
from icma.segments import words
from icma.tagger_data import example, labels_from_segments, silver_labels, tokens
from icma.tagger_score import score, score_matn

YAHYA = "يَحْيَى"
UBADA = "عُبَادَةَ"


def _hadith(text: str, names: tuple[str, ...], matn: str) -> Hadith:
    start = text.index(matn)
    mentions = tuple(Mention(Span(text.index(n), text.index(n) + len(n)), None) for n in names)
    return Hadith(
        id=1,
        book_id=2,
        number_in_book=1,
        page=1,
        type=HadithType.MARFU,
        grade_ar="",
        text_ar=text,
        matn_span=Span(start, start + len(matn)),
        mentions=mentions,
    )


def test_tokens_keep_marks_between_words_and_drop_vowel_marks() -> None:
    text = f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي"
    toks, word_at = tokens(text, words(text))
    assert toks == ["حدثنا", "يحيى", "،", "عن", "عبادة", "،", "قال", ":", "خذوا", "عني"]
    assert word_at == [0, 1, 3, 4, 6, 8, 9]


def test_tokens_expand_salla_ligature_without_shifting_word_count() -> None:
    text = "قَالَ رَسُولُ اللَّهِ ﷺ : إِنَّ الدِّينَ يُسْرٌ"
    found = words(text)
    toks, word_at = tokens(text, found)
    assert "\ufdfa" not in toks
    assert toks[3:7] == ["صلى", "الله", "عليه", "وسلم"]
    assert len(word_at) == len(found)
    assert [toks[i] for i in word_at] == ["قال", "رسول", "الله", "إن", "الدين", "يسر"]


def test_silver_labels_keep_blessing_in_chain_and_move_dropped_opening_into_matn() -> None:
    text = f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} رَضِيَ اللَّهُ عَنْهُ ، قَالَ : قَالَ رَسُولُ اللَّهِ ﷺ : إِنَّ الدِّينَ يُسْرٌ كُلُّهُ"
    labels = silver_labels(_hadith(text, (YAHYA, UBADA), "الدِّينَ يُسْرٌ كُلُّهُ"))
    assert labels == ["chain"] * 7 + ["link"] * 4 + ["matn"] * 4


def test_silver_labels_start_a_story_at_its_bare_an() -> None:
    text = f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، أَنَّ رَجُلًا أَتَى النَّبِيَّ ﷺ"
    labels = silver_labels(_hadith(text, (YAHYA, UBADA), "رَجُلًا أَتَى النَّبِيَّ ﷺ"))
    assert labels == ["chain"] * 4 + ["matn"] * 4


@pytest.mark.parametrize(
    ("text", "matn"),
    [
        # a story inside the chain part
        (f"حَدَّثَنَا {YAHYA} وَكَانَ ثِقَةً ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي خُذُوا", "خُذُوا عَنِّي خُذُوا"),
        # a formula before the matn
        (f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، نَحْوَهُ قَالَ : خُذُوا عَنِّي خُذُوا", "خُذُوا عَنِّي خُذُوا"),
        # words that are not link words between the last name and the matn
        (f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، أَنَّهُ دَخَلَ فَقَالَ : خُذُوا عَنِّي خُذُوا", "خُذُوا عَنِّي خُذُوا"),
        # words after the span
        (f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي خُذُوا . قَالَ : حَسَنٌ", "خُذُوا عَنِّي خُذُوا"),
        # a matn too short to trust
        (f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي", "خُذُوا عَنِّي"),
    ],
)
def test_silver_labels_skip_ambiguous_entries(text: str, matn: str) -> None:
    assert silver_labels(_hadith(text, (YAHYA, UBADA), matn)) is None


def test_silver_labels_need_a_marked_name_before_the_matn() -> None:
    text = f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي خُذُوا"
    assert silver_labels(_hadith(text, (), "خُذُوا عَنِّي خُذُوا")) is None


def test_labels_from_segments_and_example_check_the_word_count() -> None:
    assert labels_from_segments([[0, "chain"], [4, "link"], [5, "matn"]], 7) == (
        ["chain"] * 4 + ["link"] + ["matn"] * 2
    )
    text = f"حَدَّثَنَا {YAHYA} ، عَنْ {UBADA} ، قَالَ : خُذُوا عَنِّي خُذُوا"
    hadith = _hadith(text, (YAHYA, UBADA), "خُذُوا عَنِّي خُذُوا")
    assert example(hadith, 9, "claude", ["chain"] * 4 + ["link"] + ["matn"] * 3).word_at == (
        0,
        1,
        3,
        4,
        6,
        8,
        9,
        10,
    )
    with pytest.raises(ValueError, match="7 labels for 8 words"):
        example(hadith, 9, "claude", ["chain"] * 7)


def test_score_counts_words_entries_matn_and_each_label() -> None:
    reference = {
        1: ["chain", "chain", "link", "matn", "matn"],
        2: ["chain", "matn", "matn", "comment"],
    }
    predicted = {
        1: ["chain", "chain", "matn", "matn", "matn"],
        2: ["chain", "matn", "matn", "comment"],
    }
    s = score(reference, predicted)
    assert s.words_right == pytest.approx(8 / 9)
    assert s.entries_right == pytest.approx(1 / 2)
    assert s.matn_precision == pytest.approx(4 / 5)
    assert (s.matn_recall, s.matn_exact) == (1.0, 0.5)
    assert s.per_label_f1 == {
        "chain": 1.0,
        "link": 0.0,
        "matn": pytest.approx(8 / 9),
        "formula": None,
        "comment": 1.0,
    }


def test_score_matn_takes_a_bare_span() -> None:
    reference = {1: ["chain", "link", "matn", "matn"]}
    s = score_matn(reference, {1: {1, 2}})
    assert (s.words_right, s.matn_precision, s.matn_recall, s.matn_exact) == (None, 0.5, 0.5, 0.0)
