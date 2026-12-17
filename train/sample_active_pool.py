"""Active Learning Round 1: Scan a diverse, leak-free unlabeled pool from hadith-kg.db
with the 5-fold CAMeLBERT-CA v3 CRF ensemble and extract the most uncertain entries
for targeted labeling.

Zero test leakage: excludes all existing labeled hadith_ids and all meaning groups
appearing in test.jsonl or eval/gold/chain-wording/*.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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

from icma.segment_sample import held_out  # noqa: E402
from icma.segments import words  # noqa: E402
from prepare_v2_data import build_word_features, load_db_context, tokens_v2  # noqa: E402
from prepare_v3_data import add_v3_features  # noqa: E402
from tagger_v2 import (  # noqa: E402
    EntryV2,
    HadithCRFTagger,
    LABELS,
    LinearChainCRF,
    NUM_LABELS,
    get_device,
    predict_entries,
)

DB_PATH = ROOT / "data" / "raw" / "hadith-kg" / "hadith-kg.db"


def sample_unlabeled_ids(
    conn: sqlite3.Connection,
    n_scan: int,
    seed: int,
    skip_ids: set[int],
    skip_groups: set[int],
) -> list[int]:
    """Sample n_scan diverse, group-disjoint hadith_ids (50% multi-chain, 50% single-chain),
    weighted 1/sqrt(book_size) across collections, max 1 entry per meaning_group."""
    rng = random.Random(seed)
    book_sizes = dict(conn.execute("SELECT id, hadith_qty FROM books").fetchall())

    # Query entries with at least 1 sanad and length <= 5000 chars
    rows = conn.execute(
        """
        SELECT h.id, h.book_id, h.group_id, COUNT(s.id) AS n_sanads
        FROM hadiths h
        JOIN sanads s ON s.hadith_id = h.id
        WHERE LENGTH(h.nass) BETWEEN 60 AND 5000
        GROUP BY h.id
        """
    ).fetchall()

    multi: list[tuple[float, int, int | None]] = []
    single: list[tuple[float, int, int | None]] = []
    for hid, book_id, group_id, n_sanads in rows:
        if hid in skip_ids:
            continue
        if group_id is not None and group_id in skip_groups:
            continue
        w = 1.0 / math.sqrt(max(book_sizes.get(book_id, 1), 1))
        # Efraimidis-Spirakis weighted key
        key = rng.random() ** (1.0 / w)
        if n_sanads > 1:
            multi.append((key, hid, group_id))
        else:
            single.append((key, hid, group_id))

    multi.sort(reverse=True)
    single.sort(reverse=True)

    picked: list[int] = []
    seen_groups: set[int] = set()
    half = n_scan // 2
    for bucket, quota in ((multi, half), (single, n_scan - half)):
        cnt = 0
        for _, hid, gid in bucket:
            if gid is not None:
                if gid in seen_groups:
                    continue
                seen_groups.add(gid)
            picked.append(hid)
            cnt += 1
            if cnt >= quota:
                break
    return picked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=ROOT / "data/tagger/v3/runs/camelbert-ca-v3")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/tagger/active_r1")
    p.add_argument("--n-scan", type=int, default=6000)
    p.add_argument("--n-select", type=int, default=400)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--batch-size", type=int, default=24)
    args = p.parse_args()

    t0 = time.time()
    # Collect all already-labeled IDs and held-out test/gold groups
    skip_ids: set[int] = set()
    skip_groups: set[int] = set()
    for pth in (ROOT / "data/tagger/v3/train.jsonl", ROOT / "data/tagger/v3/test.jsonl"):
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
    print(f"Sampling {args.n_scan} diverse unlabeled entries from hadith-kg.db...", flush=True)
    scan_ids = sample_unlabeled_ids(conn, args.n_scan, args.seed, skip_ids, skip_groups)
    print(f"Sampled {len(scan_ids)} entries in {time.time() - t0:.1f}s; building v3 features...", flush=True)

    # Build v3 features in chunks of 1000
    entries: list[EntryV2] = []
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
                EntryV2(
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
            }
    conn.close()
    print(f"Built v3 features for {len(entries)} entries ({time.time() - t0:.1f}s)", flush=True)

    # Run all 5 folds of CAMeLBERT-CA v3 on MPS and accumulate exact probabilities
    fold_dirs = sorted(args.run_dir.glob("fold-*"))
    assert len(fold_dirs) >= 1, f"No fold-* dirs in {args.run_dir}"
    dev = get_device()
    first_ckpt = torch.load(fold_dirs[0] / "best.pt", map_location="cpu", weights_only=False)
    model_name = first_ckpt["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_pieces = int(first_ckpt["max_pieces"])
    stride = int(first_ckpt["stride"])
    feat_dim = len(entries[0].word_feats[0])

    probs_acc: dict[int, torch.Tensor] = {}
    start_acc = torch.zeros(NUM_LABELS)
    end_acc = torch.zeros(NUM_LABELS)
    trans_acc = torch.zeros(NUM_LABELS, NUM_LABELS)
    n_folds = len(fold_dirs)

    for fdir in fold_dirs:
        ft0 = time.time()
        ckpt = torch.load(fdir / "best.pt", map_location="cpu", weights_only=False)
        model = HadithCRFTagger(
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

        _, margs, _ = predict_entries(
            model, entries, tokenizer, max_pieces, stride, "full", args.batch_size, dev
        )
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
        print(f"Scored {fdir.name} ({len(entries)} entries) in {time.time() - ft0:.1f}s", flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()

    # Decode averaged marginals with light CRF smoothing and compute matn_conf
    smooth_crf = LinearChainCRF(NUM_LABELS)
    with torch.no_grad():
        smooth_crf.start_transitions.copy_(start_acc * 0.25)
        smooth_crf.end_transitions.copy_(end_acc * 0.25)
        smooth_crf.transitions.copy_(trans_acc * 0.25)

    scored: list[dict] = []
    for hid in sorted(probs_acc):
        avg_p = probs_acc[hid].clamp(min=1e-7)
        log_p = avg_p.log().unsqueeze(0)
        mask = torch.ones((1, log_p.size(1)), dtype=torch.bool)
        path = smooth_crf.viterbi_decode(log_p, mask)[0]
        p_matn_bin = [
            float(avg_p[i, 2].item()) if path[i] == 2 else float(1.0 - avg_p[i, 2].item())
            for i in range(len(path))
        ]
        chosen_p = [float(avg_p[i, path[i]].item()) for i in range(len(path))]
        matn_conf = min(p_matn_bin)
        min_conf = min(chosen_p)
        worst_idx = min(range(len(p_matn_bin)), key=lambda i: p_matn_bin[i])
        scored.append(
            {
                "hadith_id": hid,
                "matn_conf": round(matn_conf, 5),
                "min_conf": round(min_conf, 5),
                "worst_word_idx": worst_idx,
                "draft_labels": [LABELS[t] for t in path],
            }
        )

    # Distribution stats across all scanned entries
    n_tot = len(scored)
    c_ge94 = sum(x["matn_conf"] >= 0.94 for x in scored)
    c_ge90 = sum(x["matn_conf"] >= 0.90 for x in scored)
    c_lt90 = sum(x["matn_conf"] < 0.90 for x in scored)
    c_lt80 = sum(x["matn_conf"] < 0.80 for x in scored)

    # Select top n_select most uncertain entries (matn_conf ascending, capping at max 15 per book
    # so one giant commentary book doesn't dominate the active-learning batch!)
    scored.sort(key=lambda x: x["matn_conf"])
    selected: list[dict] = []
    book_counts: Counter[int] = Counter()
    for item in scored:
        if len(selected) >= args.n_select:
            break
        m = meta_by_id[item["hadith_id"]]
        if book_counts[m["book_id"]] >= 15:
            continue
        book_counts[m["book_id"]] += 1
        rec = dict(m)
        rec.update(item)
        selected.append(rec)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.out_dir / f"pool_{len(selected)}.jsonl"
    with pool_path.open("w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Save concise summary + 10 preview examples
    previews = []
    for rec in selected[:12]:
        w = rec["words"]
        wi = rec["worst_word_idx"]
        lo, hi = max(0, wi - 6), min(len(w), wi + 7)
        previews.append(
            {
                "hadith_id": rec["hadith_id"],
                "book": rec["book_name"],
                "n_sanads": rec["n_sanads"],
                "matn_conf": rec["matn_conf"],
                "worst_word": f"[{wi}] {w[wi]} ({rec['draft_labels'][wi]})",
                "snippet": " ".join(w[lo:hi]),
            }
        )

    summary = {
        "n_scanned": n_tot,
        "elapsed_sec": round(time.time() - t0, 1),
        "conf_ge_0.94": f"{c_ge94}/{n_tot} ({100*c_ge94/n_tot:.1f}%)",
        "conf_ge_0.90": f"{c_ge90}/{n_tot} ({100*c_ge90/n_tot:.1f}%)",
        "conf_lt_0.90": f"{c_lt90}/{n_tot} ({100*c_lt90/n_tot:.1f}%)",
        "conf_lt_0.80": f"{c_lt80}/{n_tot} ({100*c_lt80/n_tot:.1f}%)",
        "selected": len(selected),
        "selected_max_conf": selected[-1]["matn_conf"] if selected else 0.0,
        "selected_unique_books": len(book_counts),
        "selected_multi_chain": sum(r["n_sanads"] > 1 for r in selected),
        "previews": previews,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ACTIVE POOL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
