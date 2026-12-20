from pathlib import Path

from icma.analysis.tagger import apply_matn_spans, load_predictions, run_tagger
from icma.analysis.variants import ChainText, group_variants, wording_chain_texts
from icma.models import Chain, Hadith, HadithType, Mention, NarratorLink, Span, Tradition

TEXT = "حدثنا فلان عن فلان قال خذوا عني البكر بالبكر"


def hadith(hid: int, span: Span | None) -> Hadith:
    return Hadith(hid, 1, hid, 1, HadithType.MARFU, "", TEXT, span, ())


def chain(cid: int, hid: int) -> Chain:
    return Chain(cid, hid, "", (NarratorLink(1), NarratorLink(2)))


TRADITION = Tradition(
    books=(),
    narrators=(),
    hadiths=(hadith(10, Span(23, 31)), hadith(11, None)),
    chains=(chain(1, 10), chain(2, 11)),
)


def test_variants_group_by_normalized_text_largest_first() -> None:
    texts = [
        ChainText(1, 10, "خُذُوا عَنِّي", "extracted"),
        ChainText(2, 11, "خذوا عني", "inherited"),
        ChainText(3, 12, "البكر بالبكر", "extracted"),
        ChainText(4, 12, None, "missing"),
    ]
    variants = group_variants(texts)
    assert [(v.id, v.chain_ids) for v in variants] == [("V1", (1, 2)), ("V2", (3,))]


def test_wording_chain_texts_applies_tagger_spans_and_strict_inheritance() -> None:
    text = (
        "حدثنا يحيى عن الحسن عن عبادة قال رسول الله ﷺ: خذوا عني، "
        "وحدثنا عمرو عن الحسن بمثله، "
        "وحدثنا حجاج عن الحسن بنحوه"
    )
    mentions = tuple(
        Mention(Span(text.index(name), text.index(name) + len(name)), nid)
        for name, nid in (("يحيى", 10), ("الحسن", 40), ("عبادة", 50), ("عمرو", 11), ("حجاج", 15))
    )
    h2 = text.index("الحسن", text.index("عمرو"))
    h3 = text.index("الحسن", text.index("حجاج"))
    all_mentions = tuple(
        sorted(
            (*mentions, Mention(Span(h2, h2 + 5), 40), Mention(Span(h3, h3 + 5), 40)),
            key=lambda m: m.span.start,
        )
    )
    h_multi = Hadith(100, 1, 1, 1, HadithType.MARFU, "", text, None, all_mentions)
    single_text = "حدثنا مجهول قال: البكر بالبكر"
    h_single = Hadith(101, 1, 2, 1, HadithType.MARFU, "", single_text, None, ())
    trad = Tradition(
        books=(),
        narrators=(),
        hadiths=(h_multi, h_single),
        chains=(
            Chain(
                1, 100, "", (NarratorLink(50), NarratorLink(40), NarratorLink(10), NarratorLink(1))
            ),
            Chain(
                2, 100, "", (NarratorLink(50), NarratorLink(40), NarratorLink(11), NarratorLink(1))
            ),
            Chain(
                3, 100, "", (NarratorLink(50), NarratorLink(40), NarratorLink(15), NarratorLink(1))
            ),
            Chain(4, 101, "", (NarratorLink(50), NarratorLink(1))),
        ),
    )
    spans = {
        100: (Span(text.index("خذوا عني"), text.index("خذوا عني") + len("خذوا عني")),),
        101: (Span(single_text.index("البكر"), len(single_text)),),
    }
    texts, warnings = wording_chain_texts(trad, spans)
    by_id = {t.chain_id: (t.text_ar, t.source) for t in texts}
    assert by_id == {
        1: ("خذوا عني", "extracted"),
        2: ("خذوا عني", "inherited"),
        3: (None, "missing"),  # نحوه is similar, never inherited
        4: ("البكر بالبكر", "extracted"),
    }
    assert warnings == []


def test_tagger_predictions_cache_and_apply(tmp_path: Path) -> None:
    cache = tmp_path / "preds.jsonl"
    cache.write_text(
        '{"hadith_id": 10, "matn_conf": 0.99, "route": "local_auto", '
        '"matn_spans": [{"char_start": 23, "char_end": 31}]}\n',
        encoding="utf-8",
    )
    preds = load_predictions(cache)
    assert preds[10].matn_spans == (Span(23, 31),)
    hit = run_tagger(
        tmp_path / "unused.db",
        [10],
        cache,
        train_python=tmp_path / "missing_py",
        predict_script=tmp_path / "missing_script",
    )
    assert hit[10].matn_spans == (Span(23, 31),)
    updated = apply_matn_spans(TRADITION, {10: (Span(23, 44),)})
    assert updated.hadiths[0].matn_span == Span(23, 44)
    assert updated.hadiths[1].matn_span is None
