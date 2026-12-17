#!/usr/bin/env python3
"""Apply the 2026-12-14 blind-verified scorecard fixes + Ahmed's 4 convention rulings (1B, 2A, 3A, 4A).

Reads:  data/tagger/v4_prenov9/test.jsonl  (NEVER modified)
Writes: data/tagger/v4_prenov9/test_gold_audited.jsonl

Applies:
1. 8 indisputable settled-rule bug fixes verified word-by-word (see eval/test_scorecard_audit_2026-12-14.md).
2. Ahmed's 2026-12-14 convention rulings across all 300 entries:
   - 1B: Bare أن/أنه/أنها/أنهن/أنهم/أنهما directly after chain (with no قال) -> link (24 spans across 23 entries).
   - 2A: Bare anonymous closing يعني X glosses at end of matn -> comment (302516, 385692, 652400).
   - 3A: Separate reports/opinions quoted inside a closing note -> comment (123548, 155895).
   - 4A: Narration-session note after formula -> comment (492069); chain-name/confirmation stays chain (690626).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
from icma.segments import check as check_segments  # noqa: E402

IN_PATH = ROOT / "data" / "tagger" / "v4_prenov9" / "test.jsonl"
OUT_PATH = ROOT / "data" / "tagger" / "v4_prenov9" / "test_gold_audited.jsonl"

VALID_LABELS = {"chain", "link", "matn", "formula", "comment"}
BARE_ANN_WORDS = {"ان", "انه", "انها", "انهن", "انهم", "انهما"}

# Explicit span fixes: hadith_id -> list of (start_inc, end_inc, old_label, new_label, first_word, last_word)
EXPLICIT_FIXES: dict[int, list[tuple[int, int, str, str, str, str]]] = {
    # --- 8 indisputable settled-rule bugs ---
    142382: [(89, 99, "matn", "comment", "قال", "جميعا")],
    218625: [
        (36, 36, "formula", "comment", "قال", "قال"),
        (37, 44, "matn", "comment", "وكتب", "الامصار"),
    ],
    306575: [(46, 46, "matn", "link", "للانصار", "للانصار")],
    340825: [(96, 111, "matn", "comment", "قال", "طلحه")],
    380761: [(31, 48, "matn", "comment", "وقال", "الصلاه")],
    442163: [(101, 170, "matn", "comment", "قال", "موعدي")],
    658969: [(65, 71, "matn", "comment", "قال", "لامه")],
    673273: [(64, 73, "matn", "comment", "قال", "فيه")],
    # --- Ruling 2A: bare anonymous closing يعني glosses -> comment ---
    302516: [(34, 37, "matn", "comment", "يعني", "العصر")],
    385692: [(57, 58, "matn", "comment", "يعني", "الحبل")],
    652400: [(46, 47, "matn", "comment", "يعني", "الديك")],
    # --- Ruling 3A: separate reports/opinions in closing note -> comment ---
    123548: [
        (101, 102, "link", "comment", "انه", "قال"),
        (103, 111, "matn", "comment", "كان", "دع"),
    ],
    155895: [(60, 95, "matn", "comment", "ولكن", "مطرنا")],
    # --- Ruling 4A: narration-session note after formula -> comment ---
    492069: [(96, 101, "matn", "comment", "وابن", "ذلك")],
}


def labels_to_segments(labels: list[str]) -> list[tuple[int, str]]:
    segs: list[tuple[int, str]] = []
    for i, lbl in enumerate(labels):
        if not segs or segs[-1][1] != lbl:
            segs.append((i, lbl))
    return segs


def main() -> None:
    rows = [json.loads(line) for line in IN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 300, f"Expected 300 test entries, got {len(rows)}"

    seen_explicit: set[int] = set()
    ruling_1b_entries: list[tuple[int, int, str]] = []
    modified_ids: set[int] = set()
    total_words_changed = 0

    out_lines: list[str] = []
    for row in rows:
        hid = row["hadith_id"]
        words = row["words"]
        labels = list(row["labels"])
        assert len(words) == len(labels), f"Word/label length mismatch on {hid}"
        changed = False

        # 1. Explicit fixes (8 bugs + Rulings 2A, 3A, 4A)
        if hid in EXPLICIT_FIXES:
            seen_explicit.add(hid)
            for start, end, old_lbl, new_lbl, first_w, last_w in EXPLICIT_FIXES[hid]:
                assert 0 <= start <= end < len(words), f"Out-of-range span on {hid}: {start}..{end}"
                assert words[start] == first_w, f"{hid} word[{start}]={words[start]!r} != {first_w!r}"
                assert words[end] == last_w, f"{hid} word[{end}]={words[end]!r} != {last_w!r}"
                for idx in range(start, end + 1):
                    assert labels[idx] == old_lbl, (
                        f"{hid} word[{idx}] ({words[idx]}) had label {labels[idx]!r}, expected {old_lbl!r}"
                    )
                    labels[idx] = new_lbl
                    total_words_changed += 1
                    changed = True

        # 2. Ruling 1B: bare أن/أنه/أنها/أنهن/أنهم/أنهما directly after chain -> link
        for i in range(1, len(words)):
            if labels[i - 1] == "chain" and labels[i] == "matn" and words[i] in BARE_ANN_WORDS:
                labels[i] = "link"
                ruling_1b_entries.append((hid, i, words[i]))
                total_words_changed += 1
                changed = True

        if changed:
            modified_ids.add(hid)
            row = dict(row)
            row["labels"] = labels

        assert all(lbl in VALID_LABELS for lbl in labels), f"Invalid label in {hid}"
        check_segments(row["text_ar"], labels_to_segments(labels))
        out_lines.append(json.dumps(row, ensure_ascii=False))

    assert seen_explicit == set(EXPLICIT_FIXES.keys()), f"Missing explicit fixes: {set(EXPLICIT_FIXES) - seen_explicit}"
    OUT_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_lines)} verified entries to {OUT_PATH}")
    print(f"Total unique entries modified: {len(modified_ids)}, total words changed: {total_words_changed}")
    print(f"Explicit fixes applied: {len(seen_explicit)} entries")
    print(f"Ruling 1B applied: {len(ruling_1b_entries)} spans across {len({x[0] for x in ruling_1b_entries})} entries")


if __name__ == "__main__":
    main()
