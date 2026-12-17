"""Build v3 feature-enriched datasets (42 leak-free per-word features from hadith-kg.db).

Extends v2 (32 features) with 10 high-signal features targeting the exact remaining error modes
found in our error audit (scene-setting stories, post-matn narrator remarks, formula boundaries,
and link boundaries):
  32: dist_to_kg_start_signed  clamped (i - first_kg_matn) / 20.0 in [-1, 1]
  33: dist_to_kg_end_signed    clamped (i - last_kg_matn) / 20.0 in [-1, 1]
  34: has_later_top_mention    1 if another Sahabi/top-of-chain mention starts AFTER word i
  35: before_first_prophet     1 if word i is before first رسول الله / النبي / ﷺ in entry
  36: after_first_prophet      1 if word i is after first رسول الله / النبي / ﷺ in entry
  37: is_quote_verb            1 if normalized word is قال/فقال/قالت/يقول/تقول/سمعت/حدثنا/اخبرنا
  38: is_formula_lex           1 if normalized word is in collector wording-formula lexicon
  39: is_comment_cue           1 if normalized word is in collector comment/takhrij/grading lexicon
  40: is_mid_narrator_post_kg  1 if word is an intermediate/post-Companion narrator mention AFTER kg_matn
  41: in_simplified_comment_cue 1 if word is at/after a post-kg_matn comment cue word (رواه/اخرجه/صحيح/ضعيف/قال ابو عيسي...)
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.arabic import normalize  # noqa: E402
from icma.segments import words  # noqa: E402
from prepare_v2_data import (  # noqa: E402
    DB_PATH,
    FEAT_NAMES as V2_FEAT_NAMES,
    FINAL_DIR,
    assign_stratified_group_folds,
    build_word_features,
    load_db_context,
    tokens_v2,
)

OUT_DIR = ROOT / "data" / "tagger" / "v3"

V3_EXTRA_NAMES = [
    "dist_to_kg_start_signed",
    "dist_to_kg_end_signed",
    "has_later_top_mention",
    "before_first_prophet",
    "after_first_prophet",
    "is_quote_verb",
    "is_formula_lex",
    "is_comment_cue",
    "is_mid_narrator_post_kg",
    "after_post_kg_comment_cue",
]
FEAT_NAMES = V2_FEAT_NAMES + V3_EXTRA_NAMES
assert len(FEAT_NAMES) == 42

QUOTE_VERBS = {
    "قال", "فقال", "وقال", "قالت", "فقالت", "وقالت", "يقول", "فيقول", "تقول",
    "سمعت", "سمعنا", "سمع", "حدثنا", "وحدثنا", "حدثني", "اخبرنا", "واخبرنا", "اخبرني",
    "انبانا", "قالا", "قالوا",
}
FORMULA_LEX = {
    "مثله", "بمثله", "نحوه", "بنحوه", "بمعناه", "معناه", "واللفظ", "اللفظ", "لفظه",
    "لفظ", "بهذا", "الاسناد", "الحديث", "وزاد", "زاد", "ونقص", "غير", "الا",
    "احدهما", "احدهم", "كلاهما", "جميعا", "يذكر", "يقل", "سواء", "نحو",
}
COMMENT_CUES = {
    "رواه", "اخرجه", "اخرجاه", "متفق", "صحيح", "حسن", "ضعيف", "غريب", "منكر",
    "مرسل", "موقوف", "مقطوع", "اسناده", "رجاله", "ثقات", "الشيخين", "البخاري",
    "مسلم", "الترمذي", "النسائي", "داود", "ماجه", "احمد", "الحاكم", "الدارقطني",
    "البيهقي", "الطبراني", "عيسي", "الباب", "يعني", "تفسيره", "معني", "كذا",
}


def add_v3_features(info: dict, found, v2_feats: list[list[float]]) -> list[list[float]]:
    text_ar: str = info["text_ar"]
    n = len(found)
    norm_words = [w.text for w in found]

    kg_indices = [i for i, f in enumerate(v2_feats) if f[18] > 0.5]
    first_kg = min(kg_indices) if kg_indices else -1
    last_kg = max(kg_indices) if kg_indices else -1

    # Find top/Sahabi mention start indices
    top_indices = [i for i, f in enumerate(v2_feats) if f[3] > 0.5 or f[4] > 0.5]
    last_top_idx = max(top_indices) if top_indices else -1

    # Find first Prophet reference (رسول الله / النبي / ﷺ)
    first_prophet = -1
    for i, w in enumerate(found):
        nw = norm_words[i]
        after_gap = text_ar[w.span.end : found[i + 1].span.start] if i + 1 < n else text_ar[w.span.end :]
        if "\ufdfa" in after_gap or nw in ("النبي", "نبي", "الرسول"):
            first_prophet = i
            break
        if nw == "رسول" and i + 1 < n and norm_words[i + 1] == "الله":
            first_prophet = i
            break

    # First post-kg_matn comment cue
    first_post_kg_cue = -1
    if last_kg >= 0:
        for i in range(last_kg + 1, n):
            if norm_words[i] in COMMENT_CUES:
                first_post_kg_cue = i
                break

    out: list[list[float]] = []
    for i in range(n):
        f = v2_feats[i]
        nw = norm_words[i]
        if first_kg >= 0:
            ds = max(-20, min(20, i - first_kg)) / 20.0
            de = max(-20, min(20, i - last_kg)) / 20.0
        else:
            ds = 0.0
            de = 0.0
        has_later_top = 1.0 if (last_top_idx > i and f[3] < 0.5 and f[4] < 0.5) else 0.0
        bef_pr = 1.0 if (first_prophet >= 0 and i < first_prophet) else 0.0
        aft_pr = 1.0 if (first_prophet >= 0 and i > first_prophet) else 0.0
        is_qv = 1.0 if nw in QUOTE_VERBS else 0.0
        is_fl = 1.0 if nw in FORMULA_LEX else 0.0
        is_cc = 1.0 if nw in COMMENT_CUES else 0.0
        is_mid_post = 1.0 if (f[20] > 0.5 and (f[5] > 0.5 or f[6] > 0.5) and f[3] < 0.5) else 0.0
        aft_cue = 1.0 if (first_post_kg_cue >= 0 and i >= first_post_kg_cue) else 0.0

        out.append(
            f + [ds, de, has_later_top, bef_pr, aft_pr, is_qv, is_fl, is_cc, is_mid_post, aft_cue]
        )
    return out


def build_split(conn: sqlite3.Connection, src_path: Path, is_train: bool) -> list[dict]:
    src_rows = [json.loads(line) for line in src_path.open(encoding="utf-8")]
    hids = [int(r["hadith_id"]) for r in src_rows]
    ctx = load_db_context(conn, hids)
    out_rows: list[dict] = []

    for r in src_rows:
        hid = int(r["hadith_id"])
        info = ctx[hid]
        text_ar = info["text_ar"]
        found = words(text_ar)
        labels = list(r["labels"])
        toks, word_at = tokens_v2(text_ar, found)
        v2_feats, chain_summaries = build_word_features(info, found)
        v3_feats = add_v3_features(info, found, v2_feats)
        out_rows.append(
            {
                "hadith_id": hid,
                "book_id": info["book_id"],
                "book_name": info["book_name"],
                "group_id": r["group_id"],
                "type_no": info["type_no"],
                "tokens": toks,
                "word_at": word_at,
                "labels": labels,
                "word_feats": v3_feats,
                "chains": chain_summaries,
                "text_ar": text_ar,
                "words": [w.text for w in found],
            }
        )

    if is_train:
        assign_stratified_group_folds(out_rows, n_folds=5)
    return out_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    train_rows = build_split(conn, FINAL_DIR / "claude-train.jsonl", is_train=True)
    test_rows = build_split(conn, FINAL_DIR / "test.jsonl", is_train=False)
    conn.close()

    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "feat_names.json").write_text(json.dumps(FEAT_NAMES, indent=2), encoding="utf-8")
    print(f"Wrote v3: {len(train_rows)} train, {len(test_rows)} test, {len(FEAT_NAMES)} features/word")


if __name__ == "__main__":
    main()
