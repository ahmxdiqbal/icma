"""Unit tests for IJMES and Arabic search-folding utilities."""

import pytest

from icma.ijmes import build_search_norm, fold_search_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ʿUbāda b. al-Ṣāmit", "ubada b. al-samit"),
        ("al-Ḥasan al-Baṣrī", "al-hasan al-basri"),
        ("Ibn ʿAbbās", "ibn abbas"),
        ("ʾAbū Hurayra", "abu hurayra"),
        ("ā ī ū ḥ ṣ ḍ ṭ ẓ Ā Ī Ū Ḥ Ṣ Ḍ Ṭ Ẓ", "a i u h s d t z a i u h s d t z"),
        ("Mu'āwiya ‘Umar’s `Alī", "muawiya umars ali"),
        ("خُذُوا عَنِّي أَعْمَالَكُمْ", "خذوا عني اعمالكم"),
        ("  ٱلْحَسَنُ   إِبْرَاهِيمُ  آدَمُ  مُـحَـمَّـدٌ  الرَّحْمٰنِ ", "الحسن ابراهيم ادم محمد الرحمن"),
        ("", ""),
        ("   \t\n  ", ""),
    ],
)
def test_fold_search_text(raw: str, expected: str) -> None:
    assert fold_search_text(raw) == expected


def test_build_search_norm_skips_empty_and_folds_all_parts() -> None:
    result = build_search_norm(
        "Take from Me",
        "ʿUbāda b. al-Ṣāmit",
        "خُذُوا عَنِّي",
        None,
        "",
        "   ",
        "ubada-khudhu-anni",
    )
    assert result == "take from me ubada b. al-samit خذوا عني ubada-khudhu-anni"
