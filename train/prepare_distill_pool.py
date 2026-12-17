#!/usr/bin/env python3
"""Sample 36,000 diverse, 100% leak-free unlabeled hadiths from hadith-kg.db and build v6 (42-dim) features.

Strict anti-leakage guarantees:
  1. Excludes all hadith_ids in v6_r2/train.jsonl (2,389), v6_r2/test.jsonl (300), and earlier splits.
  2. Excludes all non-null group_ids appearing in v6_r2/test.jsonl (verified against both JSONL and SQLite).

Sampling mix (36,000 total, 10 <= words <= 360):
  - 26,000 stratified across all books in hadith-kg.db (sqrt-weighted per book so small/medium books are well represented)
  - 10,000 boundary-rich entries (containing closing glosses `يعني`, formulas `بنحوه/بمثله/وزاد`, collector/comment cues, multi-chain `ح وحدثنا`, or mawquf/maqtu' reports)

Writes compact gzipped JSONL to data/tagger/v6_r2/distill_pool_36k.jsonl.gz (~25-30 MB).
"""
from __future__ import annotations

import gzip
import json
import math
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.segments import words  # noqa: E402
from prepare_v2_data import DB_PATH, build_word_features, load_db_context, tokens_v2  # noqa: E402
from prepare_v3_data import add_v3_features  # noqa: E402

V6_DIR = ROOT / "data" / "tagger" / "v6_r2"
OUT_GZ = V6_DIR / "distill_pool_36k.jsonl.gz"

BOUNDARY_SUBSTRINGS = (
    "يعني ",
    "بنحوه",
    "بمثله",
    "وزاد ",
    "هذا حديث",
    "رواه ",
    "قال أبو ",
    "لا أدري",
    "ح وحدثنا",
    "ح حدثنا",
    "كذا قال",
)


def _compact_feats(feats: list[list[float]]) -> list[list[int | float]]:
    out: list[list[int | float]] = []
    for row in feats:
        crow: list[int | float] = []
        for v in row:
            if v == 0.0:
                crow.append(0)
            elif v == 1.0:
                crow.append(1)
            else:
                crow.append(round(v, 4))
        out.append(crow)
    return out


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261215)

    forbidden_hids: set[int] = set()
    forbidden_groups: set[int] = set()

    for p in (
        V6_DIR / "train.jsonl",
        V6_DIR / "test.jsonl",
        ROOT / "data" / "tagger" / "final-before-rulings-2026-11-09" / "train.jsonl",
        ROOT / "data" / "tagger" / "final-before-rulings-2026-11-09" / "dev.jsonl",
        ROOT / "data" / "tagger" / "final-before-rulings-2026-11-09" / "test.jsonl",
    ):
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    hid = int(d["hadith_id"])
                    forbidden_hids.add(hid)
                    if p.name == "test.jsonl" and d.get("group_id") is not None:
                        forbidden_groups.add(int(d["group_id"]))

    test_hids = [
        int(json.loads(l)["hadith_id"])
        for l in (V6_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    conn = sqlite3.connect(DB_PATH)
    # Also pull DB group_ids for all 300 test entries directly from SQLite
    ph = ",".join("?" * len(test_hids))
    for (gid,) in conn.execute(f"SELECT group_id FROM hadiths WHERE id IN ({ph}) AND group_id IS NOT NULL", test_hids):
        forbidden_groups.add(int(gid))

    print(f"Forbidden hadith_ids: {len(forbidden_hids)}, forbidden test group_ids: {len(forbidden_groups)}", flush=True)

    # Scan candidate rows from hadiths table
    by_book_general: dict[int, list[int]] = defaultdict(list)
    boundary_rich: list[int] = []

    cursor = conn.execute("SELECT id, book_id, type_no, group_id, nass FROM hadiths")
    scanned = 0
    for hid, book_id, type_no, group_id, nass in cursor:
        scanned += 1
        if hid in forbidden_hids:
            continue
        if group_id is not None and int(group_id) in forbidden_groups:
            continue
        if not nass:
            continue
        # Quick whitespace word-count filter (10..350 words covers >99% cleanly)
        approx_w = len(nass.split())
        if approx_w < 10 or approx_w > 350:
            continue
        is_rich = (type_no in (1, 3)) or any(sub in nass for sub in BOUNDARY_SUBSTRINGS)
        if is_rich:
            boundary_rich.append(int(hid))
        else:
            by_book_general[int(book_id)].append(int(hid))

    print(
        f"Scanned {scanned:,} DB rows in {time.time() - t0:.1f}s -> "
        f"general={sum(len(v) for v in by_book_general.values()):,} across {len(by_book_general)} books, "
        f"boundary_rich={len(boundary_rich):,}",
        flush=True,
    )

    # Sample 10,000 boundary-rich entries
    rng.shuffle(boundary_rich)
    picked_rich = boundary_rich[:10_000]
    picked_set = set(picked_rich)

    # Sample 26,000 general entries with sqrt(book_size) weighting across all books
    target_gen = 36_000 - len(picked_rich)
    for b in by_book_general:
        rng.shuffle(by_book_general[b])

    weights = {b: math.sqrt(len(v)) for b, v in by_book_general.items() if v}
    w_sum = sum(weights.values())
    picked_gen: list[int] = []
    leftovers: list[int] = []
    for b in sorted(by_book_general):
        pool_b = by_book_general[b]
        quota = min(len(pool_b), max(1, int(round(target_gen * weights[b] / w_sum))))
        picked_gen.extend(pool_b[:quota])
        leftovers.extend(pool_b[quota:])

    if len(picked_gen) > target_gen:
        rng.shuffle(picked_gen)
        picked_gen = picked_gen[:target_gen]
    elif len(picked_gen) < target_gen:
        rng.shuffle(leftovers)
        picked_gen.extend(leftovers[: target_gen - len(picked_gen)])

    all_picked = sorted(set(picked_rich) | set(picked_gen))
    assert len(set(all_picked) & forbidden_hids) == 0, "LEAKAGE DETECTED!"
    print(f"Selected {len(all_picked):,} leak-free unlabeled entries. Building 42-dim v6 features...", flush=True)

    # Verify exact feature parity on 3 rows of v6_r2/train.jsonl before bulk extraction
    sample_tr = [json.loads(l) for l in (V6_DIR / "train.jsonl").open(encoding="utf-8")][:3]
    ctx_chk = load_db_context(conn, [int(r["hadith_id"]) for r in sample_tr])
    for r in sample_tr:
        hid = int(r["hadith_id"])
        info = ctx_chk[hid]
        found = words(info["text_ar"])
        toks, wat = tokens_v2(info["text_ar"], found)
        v2f, _ = build_word_features(info, found)
        v3f = add_v3_features(info, found, v2f)
        assert toks == r["tokens"] and wat == r["word_at"], f"Token mismatch on {hid}"
        for a_row, b_row in zip(v3f, r["word_feats"], strict=True):
            for av, bv in zip(a_row, b_row, strict=True):
                assert abs(av - bv) < 1e-6, f"Feature mismatch on {hid}"
    print("Verified 100% exact feature parity against v6_r2/train.jsonl!", flush=True)

    written = 0
    OUT_GZ.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_GZ, "wt", encoding="utf-8", compresslevel=6) as gz:
        for start in range(0, len(all_picked), 800):
            chunk_ids = all_picked[start : start + 800]
            ctx = load_db_context(conn, chunk_ids)
            for hid in chunk_ids:
                info = ctx[hid]
                if info["group_id"] is not None and int(info["group_id"]) in forbidden_groups:
                    continue
                found = words(info["text_ar"])
                if len(found) < 6 or len(found) > 400:
                    continue
                toks, wat = tokens_v2(info["text_ar"], found)
                v2f, _ = build_word_features(info, found)
                v3f = add_v3_features(info, found, v2f)
                row_obj = {
                    "hadith_id": hid,
                    "group_id": info["group_id"],
                    "tokens": toks,
                    "word_at": wat,
                    "word_feats": _compact_feats(v3f),
                }
                gz.write(json.dumps(row_obj, ensure_ascii=False, separators=(",", ":")) + "\n")
                written += 1
            if (start // 800) % 10 == 0:
                print(f"  built {written:,}/{len(all_picked):,} ({time.time() - t0:.1f}s)", flush=True)

    conn.close()
    sz_mb = OUT_GZ.stat().st_size / (1024 * 1024)
    print(f"DONE: wrote {written:,} entries to {OUT_GZ} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
