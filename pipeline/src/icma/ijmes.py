"""Pure standard-library IJMES & Arabic search-folding utilities.

Matches TypeScript `foldSearchText` in `web/` identically.
"""

import re
import unicodedata

# IJMES modifier letters (ʿayn/hamza), apostrophes/quotes/backticks,
# Arabic harakat/diacritics (U+064B..U+065F, U+0670), and tatweel (U+0640).
_STRIP_RE = re.compile(r"[ʿʾ'’‘`\u064b-\u065f\u0670\u0640]")
_ALIF_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})


def fold_search_text(text: str) -> str:
    """Fold IJMES diacritics, Arabic harakat, alif variants, case, and whitespace."""
    nfkd = unicodedata.normalize("NFKD", text)
    no_combining = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    stripped = _STRIP_RE.sub("", no_combining)
    alif_norm = stripped.translate(_ALIF_MAP)
    return " ".join(alif_norm.lower().split())


def build_search_norm(*parts: str | None) -> str:
    """Join non-empty parts with spaces and fold into a normalized search string."""
    joined = " ".join(part for part in parts if part)
    return fold_search_text(joined)
