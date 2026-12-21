"""Tag all grouped hadith entries in hadith-kg.db on parallel Modal L4 GPUs using camelbert-ca-v6-student.

Usage:
  ./train/.venv/bin/modal run train/modal_tag_corpus_v6.py --shards 16
"""
from __future__ import annotations

import gzip
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-tag-corpus-v6")

hf_vol = modal.Volume.from_name("icma-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("icma-runs", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "accelerate>=1.0.0",
        "sentencepiece",
    )
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/app"})
    .add_local_dir(ROOT / "pipeline" / "src" / "icma", "/app/icma")
    .add_local_file(ROOT / "train" / "prepare_v2_data.py", "/app/prepare_v2_data.py")
    .add_local_file(ROOT / "train" / "prepare_v3_data.py", "/app/prepare_v3_data.py")
    .add_local_file(ROOT / "train" / "tagger_v2.py", "/app/tagger_v2.py")
)


def _matn_char_spans(found_words, labels: list[str], matn_labels: set[str]) -> list[list[int]]:
    """Map contiguous matn word runs to [char_start, char_end] code-point offsets."""
    spans: list[list[int]] = []
    i = 0
    n = len(labels)
    while i < n:
        if labels[i] not in matn_labels:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] in matn_labels and labels[j + 1] != "B-MATN":
            j += 1
        spans.append([found_words[i].span.start, found_words[j].span.end])
        i = j + 1
    return spans


HADITH_KG_URL = "https://huggingface.co/datasets/emadjumaah/hadith-kg/resolve/main/hadith-kg.db"


@APP.function(
    image=IMAGE,
    timeout=900,
    volumes={"/runs": runs_vol},
)
def ensure_hadith_kg_db() -> str:
    import urllib.request

    dest = Path("/runs/hadith-kg.db")
    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"[db] already cached at {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return str(dest)
    t0 = time.time()
    tmp = Path("/runs/hadith-kg.db.part")
    print(f"[db] downloading {HADITH_KG_URL} -> {dest}...", flush=True)
    urllib.request.urlretrieve(HADITH_KG_URL, tmp)
    tmp.rename(dest)
    runs_vol.commit()
    print(
        f"[db] downloaded {dest.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.1f}s",
        flush=True,
    )
    return str(dest)


@APP.function(
    image=IMAGE,
    gpu="L4",
    timeout=3600,
    volumes={"/hf-cache": hf_vol, "/runs": runs_vol},
)
def tag_shard_on_l4(shard_idx: int, num_shards: int, chunk_size: int = 2000) -> dict:
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, "/app")
    import tagger_v2 as tv2
    from icma.segments import words
    from prepare_v2_data import build_word_features, load_db_context, tokens_v2
    from prepare_v3_data import add_v3_features

    t0 = time.time()
    out_dir = Path("/runs/corpus_v6_matns")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard_{shard_idx:02d}.jsonl.gz"

    ckpt_dir = Path("/runs/v6_student/camelbert-ca-v6-student")
    crf_data = json.loads((ckpt_dir / "crf.json").read_text(encoding="utf-8"))
    n_tags = len(crf_data["start"])
    tv2.configure_label_mode("bio_matn" if n_tags == 3 else "5class")

    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    max_pieces = int(ckpt["max_pieces"])
    stride = int(ckpt["stride"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bos_id, eos_id, pad_id = tv2.special_token_ids(tokenizer)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = tv2.HadithCRFTagger(
        model_name,
        feat_dim=42,
        use_feats=True,
        use_crf=True,
        gru_hidden=int(ckpt["gru_hidden"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()

    conn = sqlite3.connect("file:/runs/hadith-kg.db?immutable=1", uri=True)
    all_ids = [
        int(r[0])
        for r in conn.execute(
            """
            SELECT DISTINCT h.id
            FROM hadiths h
            JOIN sanads s ON s.hadith_id = h.id
            WHERE h.group_id IS NOT NULL AND h.group_id > 0
            ORDER BY h.id
            """
        ).fetchall()
    ]
    shard_ids = [hid for idx, hid in enumerate(all_ids) if idx % num_shards == shard_idx]
    print(
        f"[shard {shard_idx}/{num_shards}] {len(shard_ids)} entries to tag on {dev}",
        flush=True,
    )

    matn_ids = [i for i, lbl in enumerate(tv2.LABELS) if lbl in tv2.MATN_LABELS]
    tagged = 0
    empty = 0

    with gzip.open(out_path, "wt", encoding="utf-8") as gz_out:
        for start in range(0, len(shard_ids), chunk_size):
            chunk = shard_ids[start : start + chunk_size]
            ctx = load_db_context(conn, chunk)
            entries: list[tv2.EntryV2] = []
            found_map: dict[int, list] = {}
            for hid in chunk:
                info = ctx.get(hid)
                if info is None or not info["text_ar"]:
                    empty += 1
                    continue
                found = words(info["text_ar"])
                if not found:
                    empty += 1
                    continue
                toks, word_at = tokens_v2(info["text_ar"], found)
                v2_f, _ = build_word_features(info, found)
                v3_f = add_v3_features(info, found, v2_f)
                entries.append(
                    tv2.EntryV2(
                        hadith_id=hid,
                        tokens=toks,
                        word_at=word_at,
                        labels=[],
                        word_feats=v3_f,
                        group_id=info["group_id"],
                    )
                )
                found_map[hid] = found

            if not entries:
                continue

            windows = tv2.encode_entries(entries, tokenizer, max_pieces, stride, "full")
            eval_batches = tv2.make_dynamic_batches(
                windows, max_tokens=8192, max_batch=64, shuffle=False, seed=0
            )
            best_pred: dict[tuple[int, int], tuple[int, int]] = {}
            best_marg: dict[tuple[int, int], tuple[int, list[float]]] = {}

            with torch.inference_mode():
                for group in eval_batches:
                    batch = tv2.collate_windows(group, bos_id, eos_id, pad_id)
                    batch_dev = {kk: vv.to(dev, non_blocking=True) for kk, vv in batch.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        emissions = model.forward_emissions(batch_dev)
                    emissions_f32 = emissions.float()
                    mask = batch_dev["word_mask"]
                    assert model.crf is not None
                    paths = model.crf.viterbi_decode(emissions_f32, mask)
                    log_margs = model.crf.marginals(emissions_f32, mask).cpu().tolist()

                    for b, w in enumerate(group):
                        w_len = len(w.word_indices)
                        for pos in range(w_len):
                            gw = w.word_indices[pos]
                            edge = min(pos, w_len - 1 - pos)
                            key = (w.hadith_id, gw)
                            if key not in best_pred or edge > best_pred[key][0]:
                                best_pred[key] = (edge, int(paths[b][pos]))
                                best_marg[key] = (edge, log_margs[b][pos])

            for e in entries:
                hid = e.hadith_id
                n_w = len(e.word_at)
                labels = [tv2.LABELS[best_pred[(hid, i)][1]] for i in range(n_w)]
                chosen_p: list[float] = []
                for i in range(n_w):
                    lm = best_marg[(hid, i)][1]
                    p_matn = sum(math.exp(lm[m]) for m in matn_ids)
                    chosen_p.append(p_matn if labels[i] in tv2.MATN_LABELS else 1.0 - p_matn)
                conf = round(min(chosen_p), 4) if chosen_p else 1.0
                spans = _matn_char_spans(found_map[hid], labels, tv2.MATN_LABELS)
                gz_out.write(json.dumps({"id": hid, "s": spans, "c": conf}, separators=(",", ":")) + "\n")
                tagged += 1

            elapsed = time.time() - t0
            if (start // chunk_size) % 3 == 0 or start + chunk_size >= len(shard_ids):
                rate = tagged / max(elapsed, 0.1)
                print(
                    f"[shard {shard_idx}] {tagged}/{len(shard_ids)} ({rate:.1f}/s, {elapsed:.1f}s)",
                    flush=True,
                )

    conn.close()
    runs_vol.commit()
    elapsed = time.time() - t0
    return {
        "shard": shard_idx,
        "tagged": tagged,
        "empty": empty,
        "elapsed_sec": round(elapsed, 1),
        "file": str(out_path.name),
    }


@APP.local_entrypoint()
def main(shards: int = 16) -> None:
    t0 = time.time()
    print("Ensuring hadith-kg.db is cached on Modal volume icma-runs...", flush=True)
    ensure_hadith_kg_db.remote()
    print(f"Dispatching {shards} parallel Modal L4 workers for all grouped hadith entries...", flush=True)
    results = list(tag_shard_on_l4.starmap([(i, shards) for i in range(shards)]))
    total_tagged = sum(r["tagged"] for r in results)
    print(f"All {shards} shards done: {total_tagged} entries tagged in {time.time() - t0:.1f}s", flush=True)
    for r in sorted(results, key=lambda x: x["shard"]):
        print(" ", r, flush=True)

    out_local = ROOT / "data" / "tagger" / "v6_r2" / "corpus-v6-matns.jsonl.gz"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_local, "wb") as merged:
        for i in range(shards):
            remote_p = f"corpus_v6_matns/shard_{i:02d}.jsonl.gz"
            raw_gz = b"".join(runs_vol.read_file(remote_p))
            merged.write(gzip.decompress(raw_gz))
    print(f"Merged all shards -> {out_local} ({out_local.stat().st_size / 1e6:.2f} MB)", flush=True)
