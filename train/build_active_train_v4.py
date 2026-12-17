"""Merge existing v3 training entries (1,583, with the 6 verified Claude ruling-violation
fixes applied) + Round-1 active-learning labeled entries (400 hard entries) into a clean
group-disjoint 5-fold CV training set at data/tagger/v4/train.jsonl.

The frozen 300-entry test set (data/tagger/v3/test.jsonl) is copied untouched to
data/tagger/v4/test.jsonl and strictly verified to share zero meaning groups with train.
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

V3_DIR = ROOT / "data/tagger/v3"
ACTIVE_DIR = ROOT / "data/tagger/active_r1"
OUT_DIR = ROOT / "data/tagger/v4"

# The 6 verified Claude training-set bugs found by OOF Confident Learning + Flash audit
TRAIN_BUG_FIXES = {
    413138: "use_oof",
    320193: "use_oof",
    328575: "use_oof",
    699548: "use_oof",
    322904: "use_oof",
    352363: [(29, 29, "link")],
}


def segs_to_labels(segs: list[list], n_words: int) -> list[str]:
    out: list[str] = []
    for k, (st, lab) in enumerate(segs):
        end = int(segs[k + 1][0]) if k + 1 < len(segs) else n_words
        out.extend([str(lab)] * (end - int(st)))
    assert len(out) == n_words, f"Label count {len(out)} != word count {n_words}"
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing v3 train + test
    v3_train = [json.loads(l) for l in (V3_DIR / "train.jsonl").open(encoding="utf-8")]
    v3_test = [json.loads(l) for l in (V3_DIR / "test.jsonl").open(encoding="utf-8")]
    test_ids = {int(r["hadith_id"]) for r in v3_test}
    test_groups = {r["group_id"] for r in v3_test if r["group_id"] is not None}

    # Load OOF predictions for the 5 "use_oof" train bug fixes
    oof_map: dict[int, list[str]] = {}
    for f in range(5):
        p = ROOT / f"data/tagger/v2/runs/camelbert-ca-full/fold-{f}/oof-predictions.jsonl"
        if p.exists():
            for l in p.open(encoding="utf-8"):
                d = json.loads(l)
                oof_map[int(d["hadith_id"])] = d["labels"]

    n_fixed = 0
    for r in v3_train:
        hid = int(r["hadith_id"])
        r["source"] = "claude_orig"
        if hid in TRAIN_BUG_FIXES:
            fix = TRAIN_BUG_FIXES[hid]
            if fix == "use_oof" and hid in oof_map:
                r["labels"] = list(oof_map[hid])
                n_fixed += 1
            elif isinstance(fix, list):
                labs = list(r["labels"])
                for a, b, lab in fix:
                    for wi in range(a, b + 1):
                        labs[wi] = lab
                r["labels"] = labs
                n_fixed += 1

    # Load Round-1 active-learning 400 labels
    labeled = json.loads((ACTIVE_DIR / "labeled_400.json").read_text(encoding="utf-8"))["entries"]
    existing_ids = {int(r["hadith_id"]) for r in v3_train} | test_ids
    new_hids = [int(e["hadith_id"]) for e in labeled if int(e["hadith_id"]) not in existing_ids]
    seg_by_id = {int(e["hadith_id"]): e["segments"] for e in labeled}
    src_by_id = {int(e["hadith_id"]): f"active_r1_{e['source']}" for e in labeled}

    conn = sqlite3.connect(DB_PATH)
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

    combined = v3_train + active_rows
    assign_stratified_group_folds(combined, n_folds=5)

    # Strict leak checks
    train_groups = {r["group_id"] for r in combined if r["group_id"] is not None}
    assert not (train_groups & test_groups), "Group leakage between v4 train and frozen test!"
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
        for r in v3_test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "feat_names.json").write_text(json.dumps(FEAT_NAMES, indent=2), encoding="utf-8")

    print(
        f"Built v4 dataset: {len(v3_train)} orig (fixed {n_fixed} Claude bugs) + "
        f"{len(active_rows)} active_r1 (skipped_leak={skipped_leak}) = {len(combined)} total train"
    )
    print(f"Folds: {dict(sorted(fold_sizes.items()))} | Frozen test: {len(v3_test)}")


if __name__ == "__main__":
    main()
