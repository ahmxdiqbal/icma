"""Build v2 feature-enriched tagger datasets (train + frozen test) from hadith-kg.db
and the existing final/claude-train.jsonl + final/test.jsonl splits.

Key fixes & additions over v1:
1. Expands ﷺ (U+FDFA) -> صلى الله عليه وسلم and ﷻ (U+FDFB) -> جل جلاله inside unlabelled
   mark tokens so Arabic encoders see real tokens instead of [UNK] (2,636 [UNK] -> 0).
2. Extracts 32 leak-free per-word structural features from hadith-kg.db:
   - hadith_rawis mention spans, rawis.rank_no/tabaka (Companion vs post-Companion)
   - sanad_rawis roles (collector/shaykh, mid-chain, last-in-chain, in-entry-sanads)
   - relative distances to narrator & Companion mentions
   - hadith-kg matn_span indicators (trained with feature dropout) & hadith_ayas
   - punctuation cues (ﷺ, colon) and entry type (qudsi/marfu/mawquf/maqtu, multi-chain)
3. Assigns deterministic 5-fold group-disjoint stratified CV folds on train (grouped by
   meaning group) so every ablation has a 1,583-entry out-of-fold benchmark and early stopping.
4. Stores raw vocalized text + chain narrator summaries for local Qwen3.5 MLX LoRA training.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))

from icma.arabic import is_diacritic  # noqa: E402
from icma.segments import Word, words  # noqa: E402

DB_PATH = ROOT / "data" / "raw" / "hadith-kg" / "hadith-kg.db"
FINAL_DIR = ROOT / "data" / "tagger" / "final"
OUT_DIR = ROOT / "data" / "tagger" / "v2"

FEAT_NAMES = [
    "in_mention",
    "mention_start",
    "mention_end",
    "is_sahabi",
    "is_last_in_chain",
    "is_mid_in_chain",
    "is_collector_or_shaykh",
    "in_entry_sanads",
    "not_in_entry_sanads",
    "has_tabaka",
    "tabaka_norm",
    "before_first_mention",
    "between_mentions",
    "after_last_mention",
    "before_first_top",
    "after_last_top",
    "dist_from_prev_mention",
    "dist_to_next_mention",
    "in_kg_matn",
    "before_kg_matn",
    "after_kg_matn",
    "near_kg_matn_start",
    "in_quran_aya",
    "followed_by_salla",
    "followed_by_colon",
    "preceded_by_colon",
    "rel_pos",
    "is_marfu_or_qudsi",
    "is_mawquf",
    "is_maqtu",
    "is_multi_chain",
    "n_sanads_norm",
]
assert len(FEAT_NAMES) == 32


def _plain(text: str) -> str:
    return "".join(ch for ch in text if not is_diacritic(ch))


def _marks_v2(between: str) -> list[str]:
    cleaned = _plain(between)
    cleaned = cleaned.replace("\ufdfa", " صلى الله عليه وسلم ")
    cleaned = cleaned.replace("\ufdfb", " جل جلاله ")
    return cleaned.split()


def tokens_v2(text_ar: str, found: list[Word]) -> tuple[list[str], list[int]]:
    toks: list[str] = []
    word_at: list[int] = []
    previous_end = 0
    for w in found:
        toks.extend(_marks_v2(text_ar[previous_end : w.span.start]))
        word_at.append(len(toks))
        toks.append(_plain(text_ar[w.span.start : w.span.end]))
        previous_end = w.span.end
    toks.extend(_marks_v2(text_ar[previous_end:]))
    return toks, word_at


def load_db_context(conn: sqlite3.Connection, hadith_ids: list[int]) -> dict[int, dict]:
    ph = ",".join("?" * len(hadith_ids))
    hadiths: dict[int, dict] = {}
    for row in conn.execute(
        f"""
        SELECT h.id, h.book_id, b.name, h.type_no, h.group_id, h.nass, h.matn_start, h.matn_end
        FROM hadiths h
        JOIN books b ON b.id = h.book_id
        WHERE h.id IN ({ph})
        """,
        hadith_ids,
    ):
        hid, book_id, book_name, type_no, group_id, nass, m_start, m_end = row
        hadiths[hid] = {
            "hadith_id": hid,
            "book_id": book_id,
            "book_name": book_name,
            "type_no": type_no,
            "group_id": group_id,
            "text_ar": nass,
            "matn_start": m_start,
            "matn_end": m_end,
            "mentions": [],
            "sanads": defaultdict(list),
            "ayas": [],
        }

    rawi_ids: set[int] = set()
    for hid, seq, rawi_id, start, end in conn.execute(
        f"SELECT hadith_id, seq, rawi_id, start, end FROM hadith_rawis WHERE hadith_id IN ({ph}) ORDER BY hadith_id, seq",
        hadith_ids,
    ):
        hadiths[hid]["mentions"].append((rawi_id, start, end))
        if rawi_id is not None:
            rawi_ids.add(rawi_id)

    for hid, sanad_id, pos, rawi_id in conn.execute(
        f"""
        SELECT s.hadith_id, sr.sanad_id, sr.pos, sr.rawi_id
        FROM sanads s
        JOIN sanad_rawis sr ON sr.sanad_id = s.id
        WHERE s.hadith_id IN ({ph})
        ORDER BY s.hadith_id, sr.sanad_id, sr.pos
        """,
        hadith_ids,
    ):
        hadiths[hid]["sanads"][sanad_id].append((pos, rawi_id))
        rawi_ids.add(rawi_id)

    for hid, start, end in conn.execute(
        f"SELECT hadith_id, start, end FROM hadith_ayas WHERE hadith_id IN ({ph}) ORDER BY hadith_id, seq",
        hadith_ids,
    ):
        hadiths[hid]["ayas"].append((start, end))

    rawis: dict[int, tuple[str, str, int, int]] = {}
    if rawi_ids:
        rids = sorted(rawi_ids)
        for k in range(0, len(rids), 900):
            chunk = rids[k : k + 900]
            rph = ",".join("?" * len(chunk))
            for rid, name, nickname, rank_no, tabaka in conn.execute(
                f"SELECT id, name, nickname, rank_no, tabaka FROM rawis WHERE id IN ({rph})",
                chunk,
            ):
                rawis[rid] = (name, nickname, rank_no, tabaka)

    for info in hadiths.values():
        info["rawis"] = rawis
    return hadiths


def build_word_features(info: dict, found: list[Word]) -> tuple[list[list[float]], list[dict]]:
    text_ar: str = info["text_ar"]
    n = len(found)
    rawis = info["rawis"]
    sanads: dict[int, list[tuple[int, int]]] = info["sanads"]
    n_sanads = len(sanads)

    entry_sanad_rawis: set[int] = set()
    top_rawis: set[int] = set()
    mid_rawis: set[int] = set()
    early_rawis: set[int] = set()
    chain_summaries: list[dict] = []

    for sid in sorted(sanads):
        chain = sorted(sanads[sid], key=lambda x: x[0])
        if not chain:
            continue
        max_pos = chain[-1][0]
        names = []
        for pos, rid in chain:
            entry_sanad_rawis.add(rid)
            if pos == max_pos:
                top_rawis.add(rid)
            elif pos <= 1:
                early_rawis.add(rid)
            else:
                mid_rawis.add(rid)
            rinfo = rawis.get(rid)
            if rinfo:
                rname = rinfo[1] or rinfo[0]
                is_sah = rinfo[2] == 1 or rinfo[3] == 1
                names.append(f"{rname}{'[صحابي]' if is_sah else ''}")
        chain_summaries.append({"sanad_id": sid, "narrators": names})

    # Map mentions onto word indices
    word_mention_meta: list[list[tuple[int | None, bool, bool]]] = [[] for _ in range(n)]
    mention_word_indices: list[int] = []
    top_mention_word_indices: list[int] = []

    for rawi_id, m_start, m_end in info["mentions"]:
        covered = [w.index for w in found if w.span.end > m_start and w.span.start < m_end]
        if not covered:
            continue
        first_w, last_w = covered[0], covered[-1]
        is_sah = False
        if rawi_id is not None and rawi_id in rawis:
            _, _, rank_no, tabaka = rawis[rawi_id]
            is_sah = (rank_no == 1) or (tabaka == 1)
        is_top = rawi_id in top_rawis
        for wi in covered:
            word_mention_meta[wi].append((rawi_id, wi == first_w, wi == last_w))
            mention_word_indices.append(wi)
            if is_sah or is_top:
                top_mention_word_indices.append(wi)

    first_m = min(mention_word_indices) if mention_word_indices else -1
    last_m = max(mention_word_indices) if mention_word_indices else -1
    first_top = min(top_mention_word_indices) if top_mention_word_indices else -1
    last_top = max(top_mention_word_indices) if top_mention_word_indices else -1

    # Precompute distance to prev/next mention word
    mention_set = set(mention_word_indices)
    prev_m = [-1] * n
    cur = -1
    for i in range(n):
        if i in mention_set:
            cur = i
        prev_m[i] = cur
    next_m = [-1] * n
    cur = -1
    for i in range(n - 1, -1, -1):
        if i in mention_set:
            cur = i
        next_m[i] = cur

    m_start = info["matn_start"]
    m_end = info["matn_end"]
    kg_matn_words = [
        w.index
        for w in found
        if m_start is not None and m_end is not None and w.span.end > m_start and w.span.start < m_end
    ]
    first_kg_m = min(kg_matn_words) if kg_matn_words else -1

    aya_word_set = {
        w.index
        for a_start, a_end in info["ayas"]
        for w in found
        if w.span.end > a_start and w.span.start < a_end
    }

    type_no = info["type_no"]
    is_marfu_or_qudsi = 1.0 if type_no in (0, 1) else 0.0
    is_mawquf = 1.0 if type_no == 2 else 0.0
    is_maqtu = 1.0 if type_no == 3 else 0.0
    is_multi = 1.0 if n_sanads > 1 else 0.0
    n_sanads_norm = min(n_sanads, 10) / 10.0

    feats: list[list[float]] = []
    for i, w in enumerate(found):
        m_list = word_mention_meta[i]
        in_m = 1.0 if m_list else 0.0
        m_st = 1.0 if any(st for _, st, _ in m_list) else 0.0
        m_en = 1.0 if any(en for _, _, en in m_list) else 0.0
        is_sah = 0.0
        is_top = 0.0
        is_mid = 0.0
        is_early = 0.0
        in_san = 0.0
        not_in_san = 0.0
        has_tab = 0.0
        tab_norm = 0.0
        for rid, _, _ in m_list:
            if rid is not None:
                if rid in rawis:
                    _, _, rno, tab = rawis[rid]
                    if rno == 1 or tab == 1:
                        is_sah = 1.0
                    if tab > 0:
                        has_tab = 1.0
                        tab_norm = max(tab_norm, min(tab, 15) / 15.0)
                if rid in top_rawis:
                    is_top = 1.0
                if rid in mid_rawis:
                    is_mid = 1.0
                if rid in early_rawis:
                    is_early = 1.0
                if rid in entry_sanad_rawis:
                    in_san = 1.0
                else:
                    not_in_san = 1.0

        bef_first_m = 1.0 if (first_m >= 0 and i < first_m) else 0.0
        btw_m = 1.0 if (first_m >= 0 and first_m <= i <= last_m) else 0.0
        aft_last_m = 1.0 if (last_m >= 0 and i > last_m) else 0.0
        bef_first_top = 1.0 if (first_top >= 0 and i < first_top) else 0.0
        aft_last_top = 1.0 if (last_top >= 0 and i > last_top) else 0.0

        d_prev = min(i - prev_m[i], 20) / 20.0 if prev_m[i] >= 0 else 1.0
        d_next = min(next_m[i] - i, 20) / 20.0 if next_m[i] >= 0 else 1.0

        in_kg = 1.0 if (m_start is not None and m_end is not None and w.span.end > m_start and w.span.start < m_end) else 0.0
        bef_kg = 1.0 if (m_start is not None and w.span.end <= m_start) else 0.0
        aft_kg = 1.0 if (m_end is not None and w.span.start >= m_end) else 0.0
        near_kg_s = 1.0 if (first_kg_m >= 0 and -6 <= (i - first_kg_m) <= 2) else 0.0
        in_aya = 1.0 if i in aya_word_set else 0.0

        after_gap = text_ar[w.span.end : found[i + 1].span.start] if i + 1 < n else text_ar[w.span.end :]
        before_gap = text_ar[found[i - 1].span.end : w.span.start] if i > 0 else text_ar[: w.span.start]
        fol_salla = 1.0 if "\ufdfa" in after_gap else 0.0
        fol_colon = 1.0 if ":" in after_gap else 0.0
        pre_colon = 1.0 if ":" in before_gap else 0.0
        rel_pos = i / max(n - 1, 1)

        feats.append(
            [
                in_m,
                m_st,
                m_en,
                is_sah,
                is_top,
                is_mid,
                is_early,
                in_san,
                not_in_san,
                has_tab,
                tab_norm,
                bef_first_m,
                btw_m,
                aft_last_m,
                bef_first_top,
                aft_last_top,
                d_prev,
                d_next,
                in_kg,
                bef_kg,
                aft_kg,
                near_kg_s,
                in_aya,
                fol_salla,
                fol_colon,
                pre_colon,
                rel_pos,
                is_marfu_or_qudsi,
                is_mawquf,
                is_maqtu,
                is_multi,
                n_sanads_norm,
            ]
        )

    return feats, chain_summaries


def assign_stratified_group_folds(records: list[dict], n_folds: int = 5) -> None:
    """Assign deterministic group-disjoint stratified folds (0..n_folds-1)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        gid = r["group_id"]
        key = f"g_{gid}" if gid is not None else f"h_{r['hadith_id']}"
        groups[key].append(r)

    # Sort groups by stratum (has_comment, has_formula, is_multi, -size) then key for determinism
    def group_stratum(items: list[dict]) -> tuple[int, int, int]:
        has_c = int(any("comment" in x["labels"] for x in items))
        has_f = int(any("formula" in x["labels"] for x in items))
        is_m = int(any(x["word_feats"][0][30] > 0.5 for x in items if x["word_feats"]))
        return (has_c, has_f, is_m)

    by_stratum: dict[tuple[int, int, int], list[tuple[str, list[dict]]]] = defaultdict(list)
    for k, items in groups.items():
        by_stratum[group_stratum(items)].append((k, items))

    fold_counts = [0] * n_folds
    fold_stratum_counts = [defaultdict(int) for _ in range(n_folds)]

    for stratum in sorted(by_stratum.keys(), reverse=True):
        grp_list = sorted(by_stratum[stratum], key=lambda kv: (-len(kv[1]), kv[0]))
        for _, items in grp_list:
            best_fold = min(
                range(n_folds),
                key=lambda f: (fold_stratum_counts[f][stratum], fold_counts[f], f),
            )
            for item in items:
                item["fold"] = best_fold
            fold_counts[best_fold] += len(items)
            fold_stratum_counts[best_fold][stratum] += len(items)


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
        assert len(found) == len(labels), f"hadith {hid}: {len(found)} words vs {len(labels)} labels"
        toks, word_at = tokens_v2(text_ar, found)
        feats, chain_summaries = build_word_features(info, found)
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
                "word_feats": feats,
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

    # Verify strict group disjointness across train folds and test
    test_groups = {r["group_id"] for r in test_rows if r["group_id"] is not None}
    train_groups = {r["group_id"] for r in train_rows if r["group_id"] is not None}
    assert not (test_groups & train_groups), "Group leakage between train and test!"

    fold_groups: dict[int, set[int]] = defaultdict(set)
    fold_sizes: dict[int, int] = defaultdict(int)
    for r in train_rows:
        f = r["fold"]
        fold_sizes[f] += 1
        if r["group_id"] is not None:
            fold_groups[f].add(r["group_id"])
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            assert not (fold_groups[f1] & fold_groups[f2]), f"Group leakage between folds {f1} and {f2}!"

    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "feat_names.json").write_text(json.dumps(FEAT_NAMES, indent=2), encoding="utf-8")

    print(f"Wrote {len(train_rows)} train entries (folds: {dict(sorted(fold_sizes.items()))})")
    print(f"Wrote {len(test_rows)} test entries (frozen original labels)")
    print(f"Features per word: {len(FEAT_NAMES)}")


if __name__ == "__main__":
    main()
