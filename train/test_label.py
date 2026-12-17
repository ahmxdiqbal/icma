from label import entry, render

TEXT = "حَدَّثَنَا يَحْيَى، قَالَ: خُذُوا عَنِّي"


def test_entry_has_the_tokens_the_tagger_was_trained_on() -> None:
    e, found = entry(7, TEXT)
    assert e.hadith_id == 7
    assert e.tokens == ["حدثنا", "يحيى", "،", "قال", ":", "خذوا", "عني"]
    assert e.word_at == [0, 1, 3, 5, 6]
    assert e.labels == []
    assert len(found) == 5


def test_render_prints_each_segment_as_written_in_the_source_with_its_marks() -> None:
    _, found = entry(7, TEXT)
    assert render(TEXT, found, ["chain", "chain", "link", "matn", "matn"]).split("\n") == [
        "chain    حَدَّثَنَا يَحْيَى،",
        "link     قَالَ:",
        "matn     خُذُوا عَنِّي",
    ]
