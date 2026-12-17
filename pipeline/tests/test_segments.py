from icma.segment_sample import Candidate, draw
from icma.segments import Segment, check, from_labels, segments, words

TEXT = "حَدَّثَنَا يَحْيَى ، عَنْ عُبَادَةَ ، قَالَ : خُذُوا عَنِّي"


def test_words_are_numbered_over_normalized_text_and_point_into_the_source() -> None:
    found = words(TEXT)
    assert [w.text for w in found] == ["حدثنا", "يحيي", "عن", "عباده", "قال", "خذوا", "عني"]
    assert [w.index for w in found] == list(range(7))
    assert TEXT[found[0].span.start : found[0].span.end] == "حَدَّثَنَا"
    assert TEXT[found[-1].span.start : found[-1].span.end] == "عَنِّي"


def test_valid_segments_tile_the_entry() -> None:
    starts = [[0, "chain"], [4, "link"], [5, "matn"]]
    assert check(starts, 7) == []
    assert segments(starts, 7) == [
        Segment("chain", 0, 3),
        Segment("link", 4, 4),
        Segment("matn", 5, 6),
    ]


def test_from_labels_makes_one_segment_per_run_of_equal_labels() -> None:
    labels = ["chain"] * 4 + ["link", "matn", "matn"]
    assert from_labels(labels) == segments([[0, "chain"], [4, "link"], [5, "matn"]], 7)
    assert from_labels(["matn"]) == [Segment("matn", 0, 0)]
    assert from_labels([]) == []


def test_check_reports_each_kind_of_problem() -> None:
    assert check([[1, "chain"]], 7) == ["the first segment must start at word 0"]
    assert check([[0, "chain"], [0, "matn"]], 7) == ["segment at word 0 does not come after word 0"]
    assert check([[0, "chain"], [3, "chain"]], 7) == [
        "segments at words 0 and 3 have the same label"
    ]
    assert check([[0, "isnad"]], 7) == ["segment at word 0: unknown label 'isnad'"]
    assert check([[0, "chain"], [9, "matn"]], 7) == ["segment at word 9: outside words 0 to 6"]
    assert check([["0", "chain"]], 7) == ["segment ['0', 'chain'] is not [first word, label]"]
    assert check([], 7) == ["no segments"]


def _pool() -> list[Candidate]:
    pool = []
    for i in range(400):
        book = 1 if i < 300 else 2 + i % 5
        pool.append(Candidate(i, book, i // 2, 2 if i % 3 else 1, 500))
    return pool


def test_draw_is_seeded_balanced_and_keeps_held_out_groups_out() -> None:
    first = draw(_pool(), 40, 7, exclude_ids={5}, exclude_groups={10})
    assert first == draw(_pool(), 40, 7, exclude_ids={5}, exclude_groups={10})
    assert len(first) == 40
    assert sum(1 for c in first if c.chains > 1) == 20
    assert all(c.hadith_id != 5 and c.group_id != 10 for c in first)


def test_draw_gives_small_collections_more_than_their_share() -> None:
    taken = draw(_pool(), 60, 3, exclude_ids=set(), exclude_groups=set())
    small = sum(1 for c in taken if c.book_id != 1)
    assert small / len(taken) > 100 / 400  # sqrt weighting favours the five small collections
