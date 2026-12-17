#!/usr/bin/env python3
"""Build the cleaned, 2026-12-14 locked-rules v5 dataset (1,983 train + 300 audited test).

Reads:
  - data/tagger/v4_prenov9/train.jsonl            (1,983 entries, never modified)
  - data/tagger/v4_prenov9/test_gold_audited.jsonl (300 locked audited test entries)
  - scratch/train_audit_228/final_train_audit.json (228 blinded A/B Pro audit results)

Applies to train:
  1. 141 verified fixes from the 228-entry blinded OOF Pro audit (59 FLIP_TO_OOF + 82 CUSTOM_FIX)
  2. 8 verified remaining Ruling 2A closing `يعني` gloss fixes -> comment
  3. 2 verified remaining Nov 8 Rule 2B direct-addressee fixes -> link
  4. Deterministic Ruling 1B (`chain -> bare أن/أنه/أنها/أنهن/أنهم/أنهما` -> link) across all 1,983 entries

Writes:
  - data/tagger/v5_locked/train.jsonl
  - data/tagger/v5_locked/test.jsonl
  - data/tagger/v5_locked/manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
from icma.segments import check as check_segments  # noqa: E402

IN_TRAIN = ROOT / "data" / "tagger" / "v4_prenov9" / "train.jsonl"
IN_TEST = ROOT / "data" / "tagger" / "v4_prenov9" / "test_gold_audited.jsonl"
AUDIT_PATH = Path(
    "/Users/ahmediqbal/.gemini/antigravity-cli/brain/9c4c319a-0c77-4a30-b4fd-6d2fefd14277/scratch/train_audit_228/final_train_audit.json"
)
OUT_DIR = ROOT / "data" / "tagger" / "v5_locked"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_LABELS = {"chain", "link", "matn", "formula", "comment"}
BARE_ANN = {"ان", "انه", "انها", "انهن", "انهم", "انهما"}

# Explicit verified fixes not already covered by the 228-entry Pro audit:
# hadith_id -> [(start_inc, end_inc, old_label, new_label, first_w, last_w)]
EXTRA_FIXES: dict[int, list[tuple[int, int, str, str, str, str]]] = {
    # Ruling 2A: verified closing anonymous `يعني X` glosses -> comment
    72871: [(56, 58, "matn", "comment", "يعني", "مصر")],
    179902: [(64, 65, "matn", "comment", "يعني", "نكاح")],
    424842: [(63, 64, "matn", "comment", "يعني", "الرخصه")],
    487810: [(34, 35, "matn", "comment", "يعني", "الاخر")],
    668317: [(19, 20, "matn", "comment", "يعني", "جعفرا")],
    699731: [(79, 81, "matn", "comment", "يعني", "ذلك")],
    383157: [(37, 38, "matn", "comment", "يعني", "عمر")],
    89888: [(54, 55, "matn", "comment", "يعني", "عائشه")],
    # Nov 8 Rule 2B: verified direct addressees right after قال رسول الله -> link
    75411: [(41, 41, "matn", "link", "لمكه", "لمكه")],
    685273: [(22, 23, "matn", "link", "لاصحاب", "الحجر")],
}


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


def main() -> None:
    train_rows = [json.loads(l) for l in IN_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in IN_TEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    audit_by_id = {int(x["hadith_id"]): x for x in json.loads(AUDIT_PATH.read_text(encoding="utf-8"))["results"]}

    assert len(train_rows) == 1983, f"Expected 1983 train, got {len(train_rows)}"
    assert len(test_rows) == 300, f"Expected 300 test, got {len(test_rows)}"

    stats = {
        "train_total": len(train_rows),
        "test_total": len(test_rows),
        "audit_flip_to_oof": 0,
        "audit_custom_fix": 0,
        "audit_keep": 0,
        "extra_2a_2b_entries": 0,
        "ruling_1b_spans": 0,
        "ruling_1b_entries": 0,
        "total_unique_train_modified": 0,
        "total_train_words_changed": 0,
    }

    seen_extra: set[int] = set()
    out_train_lines: list[str] = []
    train_hids: set[int] = set()
    train_groups: set[int] = set()

    for row in train_rows:
        hid = int(row["hadith_id"])
        train_hids.add(hid)
        if row.get("group_id") is not None:
            train_groups.add(int(row["group_id"]))

        ws = row["words"]
        orig_labels = list(row["labels"])
        labels = list(orig_labels)
        n = len(ws)
        assert len(labels) == n

        # 1. Blind Pro OOF audit fixes
        if hid in audit_by_id:
            it = audit_by_id[hid]
            act = it["action"]
            if act == "FLIP_TO_OOF":
                labels = segs_to_labels(it["final_segments"], n)
                stats["audit_flip_to_oof"] += 1
            elif act == "CUSTOM_FIX":
                labels = segs_to_labels(it["final_segments"], n)
                stats["audit_custom_fix"] += 1
            else:
                stats["audit_keep"] += 1

        # 2. Explicit 2A/2B verified fixes
        if hid in EXTRA_FIXES:
            seen_extra.add(hid)
            stats["extra_2a_2b_entries"] += 1
            for start, end, old_lbl, new_lbl, first_w, last_w in EXTRA_FIXES[hid]:
                assert ws[start] == first_w, f"{hid} ws[{start}]={ws[start]!r} != {first_w!r}"
                assert ws[end] == last_w, f"{hid} ws[{end}]={ws[end]!r} != {last_w!r}"
                for idx in range(start, end + 1):
                    assert labels[idx] == old_lbl, f"{hid}[{idx}]={labels[idx]!r} != {old_lbl!r}"
                    labels[idx] = new_lbl

        # 3. Deterministic Ruling 1B across all 1,983 entries
        hit_1b = False
        for i in range(1, n):
            if labels[i - 1] == "chain" and labels[i] == "matn" and ws[i] in BARE_ANN:
                labels[i] = "link"
                stats["ruling_1b_spans"] += 1
                hit_1b = True
        if hit_1b:
            stats["ruling_1b_entries"] += 1

        w_diff = sum(a != b for a, b in zip(orig_labels, labels))
        if w_diff > 0:
            stats["total_unique_train_modified"] += 1
            stats["total_train_words_changed"] += w_diff

        assert all(l in VALID_LABELS for l in labels)
        check_segments(row["text_ar"], labels_to_segments(labels))

        out_row = dict(row)
        out_row["labels"] = labels
        out_train_lines.append(json.dumps(out_row, ensure_ascii=False))

    assert seen_extra == set(EXTRA_FIXES.keys()), f"Missed extra fixes: {set(EXTRA_FIXES) - seen_extra}"

    # Verify zero leakage with test set & check all 300 test entries
    test_hids: set[int] = set()
    test_groups: set[int] = set()
    out_test_lines: list[str] = []
    for row in test_rows:
        hid = int(row["hadith_id"])
        test_hids.add(hid)
        if row.get("group_id") is not None:
            test_groups.add(int(row["group_id"]))
        check_segments(row["text_ar"], labels_to_segments(row["labels"]))
        out_test_lines.append(json.dumps(row, ensure_ascii=False))

    assert not (train_hids & test_hids), f"Hadith ID overlap: {train_hids & test_hids}"
    group_overlap = {g for g in (train_groups & test_groups) if g > 0}
    assert not group_overlap, f"Group ID overlap: {group_overlap}"

    (OUT_DIR / "train.jsonl").write_text("\n".join(out_train_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "test.jsonl").write_text("\n".join(out_test_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("SUCCESS! Built locked v5 dataset at", OUT_DIR)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
