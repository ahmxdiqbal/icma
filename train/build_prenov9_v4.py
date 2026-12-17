"""Build the rolled-back pre-Nov-9 v4 dataset (42 features/word):
- Original 1,583 train + 300 frozen test from data/tagger/final-before-rulings-2026-11-09/
  (keeps all 4 clean Nov 8 rules; rolls back the 3 Nov 9 scene-story/setting rules)
- Plus the 400 active-learning hard entries aligned to pre-Nov-9 rules
  (data/tagger/active_r1/labeled_400_prenov9.json)
- Total: 1,983 train entries (5 group-disjoint stratified folds) + 300 untouched frozen test entries.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.segments import words  # noqa: E402
from prepare_v2_data import (  # noqa: E402
    DB_PATH,
    assign_stratified_group_folds,
    build_word_features,
    load_db_context,
    tokens_v2,
)
from prepare_v3_data import FEAT_NAMES, add_v3_features  # noqa: E402

PRENOV9_DIR = ROOT / "data/tagger/final-before-rulings-2026-11-09"
ACTIVE_FILE = ROOT / "data/tagger/active_r1/labeled_400_prenov9.json"
OUT_DIR = ROOT / "data/tagger/v4_prenov9"


def segs_to_labels(segs: list[list], n_words: int) -> list[str]:
    out: list[str] = []
    for k, (st, lab) in enumerate(segs):
        end = int(segs[k + 1][0]) if k + 1 < len(segs) else n_words
        out.extend([str(lab)] * (end - int(st)))
    assert len(out) == n_words, f"Label count {len(out)} != word count {n_words}"
    return out


def build_rows_from_jsonl(conn: sqlite3.Connection, src_path: Path, source_tag: str) -> list[dict]:
    src_rows = [json.loads(l) for l in src_path.open(encoding="utf-8")]
    hids = [int(r["hadith_id"]) for r in src_rows]
    ctx = load_db_context(conn, hids)
    out: list[dict] = []
    for r in src_rows:
        hid = int(r["hadith_id"])
        info = ctx[hid]
        text_ar = info["text_ar"]
        found = words(text_ar)
        labels = list(r["labels"])
        assert len(labels) == len(found), f"hadith {hid}: {len(labels)} vs {len(found)}"
        toks, word_at = tokens_v2(text_ar, found)
        v2_f, chains = build_word_features(info, found)
        v3_f = add_v3_features(info, found, v2_f)
        out.append(
            {
                "hadith_id": hid,
                "book_id": info["book_id"],
                "book_name": info["book_name"],
                "group_id": r["group_id"],
                "type_no": info["type_no"],
                "tokens": toks,
                "word_at": word_at,
                "labels": labels,
                "word_feats": v3_f,
                "chains": chains,
                "text_ar": text_ar,
                "words": [w.text for w in found],
                "source": source_tag,
            }
        )
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    orig_train = build_rows_from_jsonl(conn, PRENOV9_DIR / "claude-train.jsonl", "claude_prenov9")
    frozen_test = build_rows_from_jsonl(conn, PRENOV9_DIR / "test.jsonl", "claude_prenov9_test")

    test_ids = {int(r["hadith_id"]) for r in frozen_test}
    test_groups = {r["group_id"] for r in frozen_test if r["group_id"] is not None}
    existing_ids = {int(r["hadith_id"]) for r in orig_train} | test_ids

    labeled = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))["entries"]
    new_hids = [int(e["hadith_id"]) for e in labeled if int(e["hadith_id"]) not in existing_ids]
    seg_by_id = {int(e["hadith_id"]): e["segments"] for e in labeled}
    src_by_id = {int(e["hadith_id"]): f"active_r1_{e['source']}" for e in labeled}

    ctx = load_db_context(conn, new_hids)
    conn.close()

    active_rows: list[dict] = []
    skipped_leak = 0
    for hid in new_hids:
        info = ctx[hid]
        if info["group_id"] is not None and info["group_id"] in test_groups:
            skipped_leak += 1
            continue
        text_ar = info["text_ar"]
        found = words(text_ar)
        labels = segs_to_labels(seg_by_id[hid], len(found))
        toks, word_at = tokens_v2(text_ar, found)
        v2_f, chains = build_word_features(info, found)
        v3_f = add_v3_features(info, found, v2_f)
        active_rows.append(
            {
                "hadith_id": hid,
                "book_id": info["book_id"],
                "book_name": info["book_name"],
                "group_id": info["group_id"],
                "type_no": info["type_no"],
                "tokens": toks,
                "word_at": word_at,
                "labels": labels,
                "word_feats": v3_f,
                "chains": chains,
                "text_ar": text_ar,
                "words": [w.text for w in found],
                "source": src_by_id[hid],
            }
        )

    combined = orig_train + active_rows
    assign_stratified_group_folds(combined, n_folds=5)

    # Strict leak checks
    train_groups = {r["group_id"] for r in combined if r["group_id"] is not None}
    assert not (train_groups & test_groups), "Group leakage between train and frozen test!"
    fold_groups: dict[int, set[int]] = defaultdict(set)
    fold_sizes: dict[int, int] = defaultdict(int)
    for r in combined:
        f = r["fold"]
        fold_sizes[f] += 1
        if r["group_id"] is not None:
            fold_groups[f].add(r["group_id"])
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            assert not (fold_groups[f1] & fold_groups[f2]), f"Group leakage between folds {f1} and {f2}!"

    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in frozen_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "feat_names.json").write_text(json.dumps(FEAT_NAMES, indent=2), encoding="utf-8")

    print(
        f"Built v4_prenov9: {len(orig_train)} orig + {len(active_rows)} active_r1 "
        f"(skipped_leak={skipped_leak}) = {len(combined)} total train"
    )
    print(f"Folds: {dict(sorted(fold_sizes.items()))} | Frozen pre-Nov-9 test: {len(frozen_test)}")


if __name__ == "__main__":
    main()
