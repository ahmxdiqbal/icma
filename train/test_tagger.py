from tagger import IGNORE, LABEL_ID, MAX_PIECES, Entry, Window, _choose, _windows


def test_windows_label_each_words_first_piece_and_skip_marks() -> None:
    entry = Entry(1, ["حدثنا", "،", "خذوا"], [0, 2], ["chain", "matn"])
    # the first word splits into two pieces; the mark between words is one piece
    (window,) = _windows(entry, [10, 11, 12, 13], [0, 0, 1, 2])
    assert window.piece_ids == [10, 11, 12, 13]
    assert window.targets == [LABEL_ID["chain"], IGNORE, IGNORE, LABEL_ID["matn"]]
    assert window.words == [0, -1, -1, 1]


def test_long_entries_are_covered_by_overlapping_windows() -> None:
    pieces = 1000
    entry = Entry(1, [str(i) for i in range(pieces)], list(range(pieces)), ["matn"] * pieces)
    windows = _windows(entry, list(range(pieces)), list(range(pieces)))
    assert all(len(w.piece_ids) <= MAX_PIECES for w in windows)
    covered = {word for w in windows for word in w.words}
    assert covered == set(range(pieces))
    assert windows[-1].words[-1] == pieces - 1


def test_each_word_takes_the_label_from_the_window_where_it_sits_farthest_from_an_edge() -> None:
    best: dict[tuple[int, int], tuple[int, int]] = {}
    # word 2 sits at an edge of the first window and in the middle of the second
    _choose(best, Window(1, [0, 0, 0], [0, 0, 0], [0, 1, 2]), [-1, 0, 0, 0, -1])
    _choose(best, Window(1, [0, 0, 0], [0, 0, 0], [1, 2, 3]), [-1, 4, 4, 4, -1])
    assert {w: label for (_, w), (_, label) in best.items()} == {0: 0, 1: 0, 2: 4, 3: 4}
