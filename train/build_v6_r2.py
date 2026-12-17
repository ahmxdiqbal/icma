#!/usr/bin/env python3
"""Build the v6 training dataset: 1,983 cleaned v5_locked train + 406 Round-2 targeted & hard
entries labeled under Ahmed's 2026-12-14 LOCKED rules = 2,389 train entries, plus the exact
frozen locked 300-entry audited test scorecard.

Validates every single entry with icma.segments.check() and enforces 0 hadith_id / 0 group_id
leakage with test.jsonl.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
from icma.segments import check as check_segments  # noqa: E402

IN_V5_TRAIN = ROOT / "data" / "tagger" / "v5_locked" / "train.jsonl"
IN_V5_TEST = ROOT / "data" / "tagger" / "v5_locked" / "test.jsonl"
R2_POOL = ROOT / "data" / "tagger" / "active_r2" / "pool_406.jsonl"
R2_LABELED = ROOT / "data" / "tagger" / "active_r2" / "labeled_406.json"
OUT_DIR = ROOT / "data" / "tagger" / "v6_r2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_LABELS = {"chain", "link", "matn", "formula", "comment"}
BARE_ANN = {"ان", "انه", "انها", "انهن", "انهم", "انهما"}


def segs_to_labels(segs: list[list], n: int) -> list[str]:
    labs = ["chain"] * n
    for k, (st, lb) in enumerate(segs):
        en = int(segs[k + 1][0]) if k + 1 < len(segs) else n
        for i in range(int(st), en):
            labs[i] = str(lb)
    return labs


def labels_to_segments(labels: list[str]) -> list[tuple[int, str]]:
    segs: list[tuple[int, str]] = []
    for i, lbl in enumerate(labels):
        if not segs or segs[-1][1] != lbl:
            segs.append((i, lbl))
    return segs


def assign_group_disjoint_folds(rows: list[dict], existing_folds: dict[int, int], seed: int = 20261215) -> None:
    """Keep existing v5 fold assignments intact and assign new R2 entries group-disjointly
    balanced across folds 0..4."""
    fold_counts = [0] * 5
    group_to_fold: dict[int, int] = {}
    for r in rows:
        hid = int(r["hadith_id"])
        if hid in existing_folds:
            f = existing_folds[hid]
            r["fold"] = f
            fold_counts[f] += 1
            gid = r.get("group_id")
            if gid is not None and int(gid) > 0:
                group_to_fold[int(gid)] = f

    new_by_group: dict[int, list[dict]] = defaultdict(list)
    rng = random.Random(seed)
    for r in rows:
        hid = int(r["hadith_id"])
        if hid in existing_folds:
            continue
        gid = r.get("group_id")
        key = int(gid) if (gid is not None and int(gid) > 0) else -hid
        new_by_group[key].append(r)

    group_keys = list(new_by_group.keys())
    rng.shuffle(group_keys)
    for gk in group_keys:
        if gk > 0 and gk in group_to_fold:
            f = group_to_fold[gk]
        else:
            f = min(range(5), key=lambda x: fold_counts[x])
            if gk > 0:
                group_to_fold[gk] = f
        for r in new_by_group[gk]:
            r["fold"] = f
            fold_counts[f] += 1


def main() -> None:
    v5_train = [json.loads(l) for l in IN_V5_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    v5_test = [json.loads(l) for l in IN_V5_TEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool_by_id = {int(r["hadith_id"]): r for r in map(json.loads, R2_POOL.read_text(encoding="utf-8").splitlines()) if r}
    r2_doc = json.loads(R2_LABELED.read_text(encoding="utf-8"))

    test_hids = {int(r["hadith_id"]) for r in v5_test}
    test_groups = {int(r["group_id"]) for r in v5_test if r.get("group_id") is not None and int(r["group_id"]) > 0}
    v5_hids = {int(r["hadith_id"]) for r in v5_train}
    existing_folds = {int(r["hadith_id"]): int(r["fold"]) for r in v5_train if "fold" in r}

    r2_rows: list[dict] = []
    skipped_zero_matn = 0
    for item in r2_doc["entries"]:
        hid = int(item["hadith_id"])
        assert hid not in test_hids, f"Leakage! {hid} in test"
        assert hid not in v5_hids, f"Duplicate! {hid} already in v5 train"
        p = pool_by_id[hid]
        gid = p.get("group_id")
        if gid is not None and int(gid) > 0:
            assert int(gid) not in test_groups, f"Group leakage! {hid} group {gid} in test"

        ws = p["words"]
        n = len(ws)
        labels = segs_to_labels(item["segments"], n)
        # Enforce deterministic Ruling 1B across all R2 entries
        for i in range(1, n):
            if labels[i - 1] == "chain" and labels[i] == "matn" and ws[i] in BARE_ANN:
                labels[i] = "link"
        assert all(l in VALID_LABELS for l in labels)
        check_segments(p["text_ar"], labels_to_segments(labels))

        if not any(l == "matn" for l in labels):
            skipped_zero_matn += 1

        r2_rows.append(
            {
                "hadith_id": hid,
                "book_id": p["book_id"],
                "book_name": p["book_name"],
                "group_id": p["group_id"],
                "type_no": p["type_no"],
                "tokens": p["tokens"],
                "word_at": p["word_at"],
                "labels": labels,
                "word_feats": p["word_feats"],
                "chains": p["chains"],
                "text_ar": p["text_ar"],
                "words": ws,
                "source": item["source"],
                "bucket": item.get("bucket", ""),
            }
        )

    combined = list(v5_train) + r2_rows
    assign_group_disjoint_folds(combined, existing_folds)

    # Final validation over all train + test
    tr_groups = {int(r["group_id"]) for r in combined if r.get("group_id") is not None and int(r["group_id"]) > 0}
    assert not (tr_groups & test_groups), f"Group overlap: {tr_groups & test_groups}"
    for r in combined:
        check_segments(r["text_ar"], labels_to_segments(r["labels"]))

    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8")
    (OUT_DIR / "test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v5_test) + "\n", encoding="utf-8")

    fold_dist = {f: sum(1 for r in combined if r["fold"] == f) for f in range(5)}
    manifest = {
        "v5_train": len(v5_train),
        "r2_added": len(r2_rows),
        "v6_train_total": len(combined),
        "test_total": len(v5_test),
        "r2_agreed": r2_doc["agreed"],
        "r2_arbitrated": r2_doc["arbitrated"],
        "r2_zero_matn": skipped_zero_matn,
        "fold_dist": fold_dist,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("SUCCESS! Built v6_r2 dataset at", OUT_DIR)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
