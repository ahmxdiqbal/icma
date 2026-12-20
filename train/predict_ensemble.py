"""Production local inference & confidence-routing CLI for the ICMA hadith segment tagger.

Reads entries straight from hadith-kg.db, computes the 42 leak-free per-word structural
features (narrator spans, Companion/tabaka, chain roles, Qur'an verses, hadith type,
matn_span anchors, expanded ﷺ), runs the saved multi-fold / multi-architecture CRF
ensemble locally on Apple Silicon MPS / CUDA / CPU, and outputs:
  - exact per-word labels
  - run-length [start_word, label] segments (compatible with icma.segments)
  - exact verbatim character spans of every matn segment in raw vocalized text_ar
  - calibrated matn_conf score and routing decision ('local_auto' vs 'escalate')

Example:
    train/.venv/bin/python train/predict_ensemble.py \
        --runs data/tagger/v4_prenov9/runs/camelbert-ca-v4 \
               data/tagger/v4_prenov9/runs/aramodernbert-v4 \
        --weights 0.65 0.35 --tau 0.91 \
        --group-id 730 --out data/tagger/v4_prenov9/ubada-predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
sys.path.insert(0, str(ROOT / "train"))

from icma.segments import words  # noqa: E402
from prepare_v2_data import DB_PATH, build_word_features, load_db_context, tokens_v2  # noqa: E402
from prepare_v3_data import add_v3_features  # noqa: E402
from tagger_v2 import (  # noqa: E402
    EntryV2,
    HadithCRFTagger,
    LinearChainCRF,
    MATN_LABELS,
    configure_label_mode,
    get_device,
    predict_entries,
)
import tagger_v2 as tv2  # noqa: E402


def labels_to_segments(labels: list[str]) -> list[list[object]]:
    segs: list[list[object]] = []
    for i, lab in enumerate(labels):
        if not segs or segs[-1][1] != lab:
            segs.append([i, lab])
    return segs


def matn_char_spans(text_ar: str, found_words, labels: list[str]) -> list[dict]:
    """Map contiguous `matn` word runs back to exact verbatim character spans in raw text_ar."""
    spans: list[dict] = []
    i = 0
    n = len(labels)
    while i < n:
        if labels[i] not in MATN_LABELS:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] in MATN_LABELS and labels[j + 1] != "B-MATN":
            j += 1
        c_start = found_words[i].span.start
        c_end = found_words[j].span.end
        spans.append(
            {
                "word_start": i,
                "word_end": j,
                "char_start": c_start,
                "char_end": c_end,
                "text": text_ar[c_start:c_end],
            }
        )
        i = j + 1
    return spans


def resolve_hadith_ids(conn: sqlite3.Connection, args: argparse.Namespace) -> list[int]:
    if args.ids:
        return [int(x) for x in args.ids]
    if args.group_id is not None:
        return [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM hadiths WHERE group_id = ? ORDER BY id", (args.group_id,)
            ).fetchall()
        ]
    if args.id_file is not None:
        return [int(line.strip()) for line in args.id_file.open() if line.strip()]
    raise ValueError("Provide --ids, --group-id, or --id-file")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        default=[ROOT / "data" / "tagger" / "v6_r2" / "runs" / "camelbert-ca-v6-student"],
        help="Run directory(ies) (single student dir or multi-fold teacher dir)",
    )
    p.add_argument("--weights", type=float, nargs="+", default=None)
    p.add_argument("--ids", type=int, nargs="+", default=None)
    p.add_argument("--group-id", type=int, default=None)
    p.add_argument("--id-file", type=Path, default=None)
    p.add_argument("--tau", type=float, default=0.91, help="matn_conf threshold for local_auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    weights = args.weights if args.weights else [1.0] * len(args.runs)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    conn = sqlite3.connect(args.db)
    hadith_ids = resolve_hadith_ids(conn, args)
    print(f"Loading {len(hadith_ids)} entries from {args.db.name}...", flush=True)

    entries: list[EntryV2] = []
    meta: dict[int, tuple[str, list]] = {}
    for k in range(0, len(hadith_ids), 1000):
        chunk = hadith_ids[k : k + 1000]
        ctx = load_db_context(conn, chunk)
        for hid in chunk:
            info = ctx[hid]
            found = words(info["text_ar"])
            if not found:
                continue
            toks, word_at = tokens_v2(info["text_ar"], found)
            v2_f, _ = build_word_features(info, found)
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
            meta[hid] = (info["text_ar"], found)
    conn.close()

    dev = get_device()
    feat_dim = len(entries[0].word_feats[0])

    # Resolve checkpoint directories (supports both single-model student dir and multi-fold dir)
    run_ckpts: list[tuple[list[Path], float]] = []
    first_crf_path: Path | None = None
    for rdir, rw in zip(args.runs, weights, strict=True):
        if (rdir / "best.pt").exists():
            cdirs = [rdir]
        else:
            cdirs = sorted(rdir.glob("fold-*"))
        if not cdirs:
            raise FileNotFoundError(f"No best.pt or fold-* directories in {rdir}")
        if first_crf_path is None:
            first_crf_path = cdirs[0] / "crf.json"
        run_ckpts.append((cdirs, rw))

    assert first_crf_path is not None and first_crf_path.exists()
    n_tags = len(json.loads(first_crf_path.read_text(encoding="utf-8"))["start"])
    configure_label_mode("bio_matn" if n_tags == 3 else "5class")

    emits_acc: dict[int, torch.Tensor] = {}
    start_acc = torch.zeros(tv2.NUM_LABELS)
    end_acc = torch.zeros(tv2.NUM_LABELS)
    trans_acc = torch.zeros(tv2.NUM_LABELS, tv2.NUM_LABELS)

    total_models = 0
    for cdirs, rw in run_ckpts:
        per_fold_w = rw / len(cdirs)
        first_ckpt = torch.load(cdirs[0] / "best.pt", map_location="cpu", weights_only=False)
        model_name = first_ckpt["model_name"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        max_pieces = int(first_ckpt["max_pieces"])
        stride = int(first_ckpt["stride"])

        for fdir in cdirs:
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

            _, _, emits = predict_entries(
                model, entries, tokenizer, max_pieces, stride, "full", args.batch_size, dev
            )
            c = json.loads((fdir / "crf.json").read_text(encoding="utf-8"))
            start_acc += torch.tensor(c["start"], dtype=torch.float32) * per_fold_w
            end_acc += torch.tensor(c["end"], dtype=torch.float32) * per_fold_w
            trans_acc += torch.tensor(c["trans"], dtype=torch.float32) * per_fold_w

            for hid, em in emits.items():
                em_t = torch.tensor(em, dtype=torch.float32) * per_fold_w
                if hid not in emits_acc:
                    emits_acc[hid] = em_t
                else:
                    emits_acc[hid] += em_t
            total_models += 1
            if dev.type == "mps":
                torch.mps.empty_cache()

    ens_crf = LinearChainCRF(tv2.NUM_LABELS)
    with torch.no_grad():
        ens_crf.start_transitions.copy_(start_acc)
        ens_crf.end_transitions.copy_(end_acc)
        ens_crf.transitions.copy_(trans_acc)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_auto = 0
    matn_ids = [i for i, lbl in enumerate(tv2.LABELS) if lbl in MATN_LABELS]
    with args.out.open("w", encoding="utf-8") as out_f:
        for e in entries:
            hid = e.hadith_id
            em = emits_acc[hid].unsqueeze(0)
            mask = torch.ones((1, em.size(1)), dtype=torch.bool)
            path = ens_crf.viterbi_decode(em, mask)[0]
            probs = ens_crf.marginals(em, mask)[0].detach().exp()
            labels = [tv2.LABELS[t] for t in path]
            chosen_p = [
                float(sum(probs[i, m].item() for m in matn_ids))
                if labels[i] in MATN_LABELS
                else float(1.0 - sum(probs[i, m].item() for m in matn_ids))
                for i in range(len(path))
            ]
            matn_conf = min(chosen_p) if chosen_p else 1.0
            route = "local_auto" if matn_conf >= args.tau else "escalate"
            n_auto += int(route == "local_auto")
            text_ar, found_words = meta[hid]
            rec = {
                "hadith_id": hid,
                "matn_conf": round(matn_conf, 5),
                "route": route,
                "segments": labels_to_segments(labels),
                "matn_spans": matn_char_spans(text_ar, found_words, labels),
                "labels": labels,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    print(
        f"Tagged {len(entries)} entries with {total_models} models in {dt:.1f}s -> {args.out} "
        f"| local_auto={n_auto}/{len(entries)} ({100*n_auto/max(len(entries),1):.1f}%), "
        f"escalate={len(entries)-n_auto}/{len(entries)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
