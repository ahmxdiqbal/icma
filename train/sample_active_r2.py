#!/usr/bin/env python3
"""Active Learning Round 2: Targeted rare-pattern + uncertainty mining from hadith-kg.db
using our cleaned v5 5-class + bio_matn ensembles.

Mines 500 leak-free entries across 4 surgical buckets:
  1. closing_gloss (~80): entries containing يعني / أعني in the back half
  2. closing_narrator (~140): closing narrator remarks, doubt (لا أدري/أشك), separate closing reports
  3. chain_framing_and_link_ann (~80): chain-framing stories, questions answered with chains, أخبرته/يذكر أن, وزاد في حديثه
  4. general_hard (~200): diverse random unseen entries ranked by lowest v5 matn_conf

Zero leakage: excludes all hadith_ids in v5_locked/{train,test}.jsonl and labels/segments/batch-*.json,
and all group_ids in test.jsonl and eval/gold/chain-wording/*.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.arabic import normalize  # noqa: E402
from icma.segment_sample import held_out  # noqa: E402
from icma.segments import words  # noqa: E402
from prepare_v2_data import build_word_features, load_db_context, tokens_v2  # noqa: E402
from prepare_v3_data import add_v3_features  # noqa: E402
import tagger_v2 as t2  # noqa: E402

DB_PATH = ROOT / "data" / "raw" / "hadith-kg" / "hadith-kg.db"

RE_GLOSS = re.compile(r"\b(?:يعني|اعني)\b")
RE_DOUBT_OR_CLOSING = re.compile(
    r"(?:لا ادري|ولا ادري|فلا ادري|اشك|شككت|قال قتاده|قال سفيان|قال ابن جريج|قال شعبه|قال الزهري|"
    r"قال مالك|قال الحسن|قال عطاء|قال يحيي|قال حماد|قال معمر|قال الاوزاعي|قال ايوب|قال محمد|"
    r"عمر بن عبد العزيز|سعيد بن المسيب|ولكن اخبرني|ويذكر عن|قال ابو عبيد)"
)
RE_FRAMING_OR_LINKANN = re.compile(
    r"(?:اخبرته ان|اخبره ان|يذكر ان|تذكر ان|وزاد .{1,25} في حديثه|"
    r"(?:سالت|قلت ل).{1,80}(?:فقال حدثن|فقال اخبرن|فقال سمعت))"
)


def sample_candidates(
    conn: sqlite3.Connection,
    seed: int,
    skip_ids: set[int],
    skip_groups: set[int],
) -> tuple[list[int], dict[int, str]]:
    rng = random.Random(seed)
    book_sizes = dict(conn.execute("SELECT id, hadith_qty FROM books").fetchall())

    rows = conn.execute(
        """
        SELECT h.id, h.book_id, h.group_id, h.nass, COUNT(s.id) AS n_sanads
        FROM hadiths h
        JOIN sanads s ON s.hadith_id = h.id
        WHERE LENGTH(h.nass) BETWEEN 80 AND 4500
        GROUP BY h.id
        """
    ).fetchall()

    b_gloss: list[tuple[float, int, int | None]] = []
    b_closing: list[tuple[float, int, int | None]] = []
    b_framing: list[tuple[float, int, int | None]] = []
    b_general_m: list[tuple[float, int, int | None]] = []
    b_general_s: list[tuple[float, int, int | None]] = []

    for hid, book_id, group_id, nass, n_sanads in rows:
        if hid in skip_ids:
            continue
        if group_id is not None and group_id in skip_groups:
            continue
        w = 1.0 / math.sqrt(max(book_sizes.get(book_id, 1), 1))
        key = rng.random() ** (1.0 / w)

        # Quick raw-Arabic substring pre-filter before expensive normalize()
        if ("يعني" in nass or "يَعْنِي" in nass or "أعني" in nass) and len(b_gloss) < 25000:
            norm = normalize(nass)
            # Check يعني in back 45% of text
            m_iter = list(RE_GLOSS.finditer(norm))
            if m_iter and m_iter[-1].start() >= int(len(norm) * 0.55):
                b_gloss.append((key, hid, group_id))
                continue

        if any(k in nass for k in ("أدري", "أشك", "قتادة", "سفيان", "جريج", "شعبة", "الزهري", "المسيب", "عبد العزيز", "أخبرته", "يذكر", "سألت", "وزاد")):
            norm = normalize(nass)
            if RE_FRAMING_OR_LINKANN.search(norm):
                b_framing.append((key, hid, group_id))
                continue
            m2 = list(RE_DOUBT_OR_CLOSING.finditer(norm))
            if m2 and m2[-1].start() >= int(len(norm) * 0.40):
                b_closing.append((key, hid, group_id))
                continue

        if n_sanads > 1:
            b_general_m.append((key, hid, group_id))
        else:
            b_general_s.append((key, hid, group_id))

    for lst in (b_gloss, b_closing, b_framing, b_general_m, b_general_s):
        lst.sort(reverse=True)

    quotas = [
        ("closing_gloss", b_gloss, 1000),
        ("closing_narrator", b_closing, 1400),
        ("chain_framing", b_framing, 1000),
        ("general_multi", b_general_m, 1400),
        ("general_single", b_general_s, 1200),
    ]
    picked: list[int] = []
    bucket_of: dict[int, str] = {}
    seen_groups: set[int] = set()
    seen_ids: set[int] = set()

    for bname, lst, q in quotas:
        cnt = 0
        for _, hid, gid in lst:
            if hid in seen_ids:
                continue
            if gid is not None and gid in seen_groups:
                continue
            seen_ids.add(hid)
            if gid is not None:
                seen_groups.add(gid)
            picked.append(hid)
            bucket_of[hid] = "general_hard" if bname.startswith("general") else bname
            cnt += 1
            if cnt >= q:
                break
        print(f"  Bucket {bname:18s}: scanned pool={len(lst):6d} -> took {cnt}", flush=True)
    return picked, bucket_of


def score_with_run(
    run_dir: Path,
    entries: list[t2.EntryV2],
    label_mode: str,
    batch_size: int,
) -> tuple[dict[int, list[float]], dict[int, list[bool]]]:
    """Return per-word P(matn) and Viterbi matn mask averaged across all folds of run_dir."""
    t2.configure_label_mode(label_mode)
    num_labels = t2.NUM_LABELS
    matn_ids = {1, 2} if label_mode == "bio_matn" else {2}

    fold_dirs = sorted(run_dir.glob("fold-*"))
    assert len(fold_dirs) >= 1, f"No folds in {run_dir}"
    dev = t2.get_device()
    first_ckpt = torch.load(fold_dirs[0] / "best.pt", map_location="cpu", weights_only=False)
    model_name = first_ckpt["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_pieces = int(first_ckpt["max_pieces"])
    stride = int(first_ckpt["stride"])
    feat_dim = len(entries[0].word_feats[0])

    probs_acc: dict[int, torch.Tensor] = {}
    start_acc = torch.zeros(num_labels)
    end_acc = torch.zeros(num_labels)
    trans_acc = torch.zeros(num_labels, num_labels)
    n_folds = len(fold_dirs)

    for fdir in fold_dirs:
        ft0 = time.time()
        ckpt = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
        model = t2.HadithCRFTagger(
            model_name,
            feat_dim=feat_dim,
            use_feats=True,
            use_crf=True,
            gru_hidden=int(ckpt["gru_hidden"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(dev)
        if dev.type == "mps" and model.crf is not None:
            model.crf.to("cpu")

        _, margs, _ = t2.predict_entries(model, entries, tokenizer, max_pieces, stride, "full", batch_size, dev)
        c = json.loads((fdir / "crf.json").read_text(encoding="utf-8"))
        start_acc += torch.tensor(c["start"], dtype=torch.float32) / n_folds
        end_acc += torch.tensor(c["end"], dtype=torch.float32) / n_folds
        trans_acc += torch.tensor(c["trans"], dtype=torch.float32) / n_folds

        for hid, lm in margs.items():
            pr = torch.tensor(lm, dtype=torch.float32).exp() / n_folds
            if hid not in probs_acc:
                probs_acc[hid] = pr
            else:
                probs_acc[hid] += pr
        print(f"  [{run_dir.name}/{fdir.name}] scored {len(entries)} entries in {time.time() - ft0:.1f}s", flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()

    crf = t2.LinearChainCRF(num_labels)
    with torch.no_grad():
        crf.start_transitions.copy_(start_acc * 0.25)
        crf.end_transitions.copy_(end_acc * 0.25)
        crf.transitions.copy_(trans_acc * 0.25)

    p_matn_map: dict[int, list[float]] = {}
    mask_map: dict[int, list[bool]] = {}
    for hid, avg_p in probs_acc.items():
        log_p = avg_p.clamp(min=1e-7).log().unsqueeze(0)
        mask = torch.ones((1, log_p.size(1)), dtype=torch.bool)
        path = crf.viterbi_decode(log_p, mask)[0]
        if label_mode == "bio_matn":
            pm = (avg_p[:, 1] + avg_p[:, 2]).tolist()
        else:
            pm = avg_p[:, 2].tolist()
        p_matn_map[hid] = pm
        mask_map[hid] = [t in matn_ids for t in path]
    return p_matn_map, mask_map


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/tagger/active_r2")
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    t0 = time.time()
    skip_ids: set[int] = set()
    skip_groups: set[int] = set()
    for pth in (ROOT / "data/tagger/v5_locked/train.jsonl", ROOT / "data/tagger/v5_locked/test.jsonl"):
        for line in pth.open(encoding="utf-8"):
            r = json.loads(line)
            skip_ids.add(int(r["hadith_id"]))
            if pth.name == "test.jsonl" and r.get("group_id") is not None:
                skip_groups.add(int(r["group_id"]))
    for bp in sorted((ROOT / "labels/segments").glob("batch-*.json")):
        b = json.loads(bp.read_text(encoding="utf-8"))
        for e in b["entries"]:
            skip_ids.add(int(e["hadith_id"]))
    gold_files = sorted((ROOT / "eval/gold/chain-wording").glob("*.json"))
    _, gold_groups = held_out(gold_files, DB_PATH)
    skip_groups |= {g for g in gold_groups if g is not None}

    conn = sqlite3.connect(DB_PATH)
    print(f"Sampling targeted + random Round-2 candidates (skip_ids={len(skip_ids)}, skip_groups={len(skip_groups)})...", flush=True)
    scan_ids, bucket_of = sample_candidates(conn, args.seed, skip_ids, skip_groups)
    print(f"Total candidates sampled: {len(scan_ids)} in {time.time() - t0:.1f}s; building v3 features...", flush=True)

    entries: list[t2.EntryV2] = []
    meta_by_id: dict[int, dict] = {}
    for k in range(0, len(scan_ids), 1000):
        chunk_ids = scan_ids[k : k + 1000]
        ctx = load_db_context(conn, chunk_ids)
        for hid in chunk_ids:
            info = ctx[hid]
            found = words(info["text_ar"])
            if not found:
                continue
            toks, word_at = tokens_v2(info["text_ar"], found)
            v2_f, chains = build_word_features(info, found)
            v3_f = add_v3_features(info, found, v2_f)
            entries.append(
                t2.EntryV2(
                    hadith_id=hid,
                    tokens=toks,
                    word_at=word_at,
                    labels=[],
                    word_feats=v3_f,
                    group_id=info["group_id"],
                )
            )
            meta_by_id[hid] = {
                "hadith_id": hid,
                "bucket": bucket_of[hid],
                "book_id": info["book_id"],
                "book_name": info["book_name"],
                "group_id": info["group_id"],
                "type_no": info["type_no"],
                "n_sanads": len(info["sanads"]),
                "chains": chains,
                "words": [w.text for w in found],
                "text_ar": info["text_ar"],
                "tokens": toks,
                "word_at": word_at,
                "word_feats": v3_f,
            }
    conn.close()
    print(f"Built features for {len(entries)} entries ({time.time() - t0:.1f}s)", flush=True)

    # Score with BOTH 5x CAMeLBERT-CA v5 (5-class) AND 5x CAMeLBERT-CA v5 (bio_matn)
    p5, m5 = score_with_run(ROOT / "data/tagger/v5_locked/runs/camelbert-ca-v5", entries, "5class", args.batch_size)
    pb, mb = score_with_run(ROOT / "data/tagger/v5_locked/runs/camelbert-ca-v5-biomatn", entries, "bio_matn", args.batch_size)

    # Combine uncertainty + 5class-vs-bio disagreement
    scored_by_bucket: dict[str, list[dict]] = {
        "closing_gloss": [],
        "closing_narrator": [],
        "chain_framing": [],
        "general_hard": [],
    }
    for e in entries:
        hid = e.hadith_id
        n = len(p5[hid])
        avg_pm = [0.5 * (p5[hid][i] + pb[hid][i]) for i in range(n)]
        confs = [p if p >= 0.5 else (1.0 - p) for p in avg_pm]
        matn_conf = min(confs)
        disagree = m5[hid] != mb[hid]
        # Priority score: lower = harder (bonus -0.08 if 5class and bio_matn disagree!)
        rank_score = matn_conf - (0.08 if disagree else 0.0)
        scored_by_bucket[bucket_of[hid]].append(
            {
                "hadith_id": hid,
                "bucket": bucket_of[hid],
                "matn_conf": round(matn_conf, 5),
                "disagree_5_vs_bio": disagree,
                "rank_score": round(rank_score, 5),
            }
        )

    # Target exact 500 entries across the 4 buckets
    target_quotas = [
        ("closing_gloss", 80),
        ("closing_narrator", 140),
        ("chain_framing", 80),
        ("general_hard", 200),
    ]
    selected: list[dict] = []
    book_counts: Counter[int] = Counter()
    bucket_selected: Counter[str] = Counter()

    for bname, quota in target_quotas:
        items = sorted(scored_by_bucket[bname], key=lambda x: x["rank_score"])
        for it in items:
            if bucket_selected[bname] >= quota:
                break
            m = meta_by_id[it["hadith_id"]]
            if book_counts[m["book_id"]] >= 15:
                continue
            book_counts[m["book_id"]] += 1
            bucket_selected[bname] += 1
            rec = dict(m)
            rec.update(it)
            selected.append(rec)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.out_dir / f"pool_{len(selected)}.jsonl"
    with pool_path.open("w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "n_scanned": len(entries),
        "elapsed_sec": round(time.time() - t0, 1),
        "selected_total": len(selected),
        "bucket_selected": dict(bucket_selected),
        "selected_unique_books": len(book_counts),
        "selected_disagree_5_vs_bio": sum(r["disagree_5_vs_bio"] for r in selected),
        "selected_multi_chain": sum(r["n_sanads"] > 1 for r in selected),
        "bucket_max_conf": {
            b: round(max(r["matn_conf"] for r in selected if r["bucket"] == b), 4)
            for b in bucket_selected
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ROUND-2 ACTIVE POOL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
