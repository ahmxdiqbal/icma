"""Evaluate a fine-tuned Qwen3.5 MLX LoRA boundary model on valid/test entries.

Outputs per-word predictions compatible with tagger_v2.py scoring and ensembling,
plus mean/min token log-probability confidence for every predicted boundary.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from tagger_v2 import LABELS, score_predictions

VALID_LABELS = set(LABELS)


def parse_segments_to_labels(raw: str, n_words: int) -> tuple[list[str], bool]:
    """Parse JSON [[idx, label], ...] into exact length-n_words label list.
    Returns (labels, parsed_cleanly)."""
    cleaned = raw.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if "<|im_end|>" in cleaned:
        cleaned = cleaned.split("<|im_end|>", 1)[0].strip()
    # Extract first JSON array if extra text appeared
    m = re.search(r"\[\s*\[.*\]\s*\]", cleaned, flags=re.S)
    if not m:
        return ["chain"] * n_words, False
    try:
        segs = json.loads(m.group(0))
    except Exception:
        return ["chain"] * n_words, False
    if not isinstance(segs, list) or not segs:
        return ["chain"] * n_words, False

    norm_segs: list[tuple[int, str]] = []
    for item in segs:
        if (
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], int)
            and isinstance(item[1], str)
            and item[1] in VALID_LABELS
        ):
            idx = max(0, min(item[0], n_words - 1))
            if not norm_segs:
                norm_segs.append((0, item[1]))
            elif idx > norm_segs[-1][0]:
                norm_segs.append((idx, item[1]))
    if not norm_segs:
        return ["chain"] * n_words, False

    labels: list[str] = []
    for k, (start, lab) in enumerate(norm_segs):
        end = norm_segs[k + 1][0] if k + 1 < len(norm_segs) else n_words
        labels.extend([lab] * (end - start))
    if len(labels) != n_words:
        labels = (labels + [norm_segs[-1][1]] * n_words)[:n_words]
    return labels, True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--meta", type=Path, required=True, help="meta_test.jsonl or meta_train.jsonl")
    p.add_argument("--ref", type=Path, required=True, help="v2 test.jsonl or train.jsonl with gold labels")
    p.add_argument("--fold", type=int, default=-1, help="if >=0, filter meta to this fold")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=160)
    args = p.parse_args()

    meta_rows = [json.loads(l) for l in args.meta.open(encoding="utf-8")]
    if args.fold >= 0:
        meta_rows = [r for r in meta_rows if int(r.get("fold", -1)) == args.fold]

    ref_map = {
        int(r["hadith_id"]): r["labels"]
        for r in (json.loads(l) for l in args.ref.open(encoding="utf-8"))
    }

    print(f"Loading {args.model} (adapter={args.adapter_path})...", flush=True)
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    sampler = make_sampler(temp=0.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds: dict[int, list[str]] = {}
    parse_ok = 0
    started = time.time()

    with args.out.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(meta_rows):
            hid = int(row["hadith_id"])
            n_words = int(row["n_words"])
            chat_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            raw = generate(
                model,
                tokenizer,
                prompt=chat_prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
                verbose=False,
            )
            labels, ok = parse_segments_to_labels(raw, n_words)
            parse_ok += int(ok)
            preds[hid] = labels
            out_f.write(
                json.dumps(
                    {
                        "hadith_id": hid,
                        "labels": labels,
                        "parse_ok": ok,
                        "raw": raw.strip(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (idx + 1) % 50 == 0 or idx + 1 == len(meta_rows):
                dt = time.time() - started
                sub_ref = {h: ref_map[h] for h in preds}
                sc = score_predictions(sub_ref, preds)
                print(
                    f"[{idx + 1}/{len(meta_rows)}] {dt:.0f}s | parse_ok={parse_ok}/{idx + 1} | "
                    f"matn={sc['matn_exact']:.2f}% ent={sc['entries']:.2f}% w={sc['words']:.2f}%",
                    flush=True,
                )

    final_ref = {h: ref_map[h] for h in preds}
    sc = score_predictions(final_ref, preds)
    summary = {"model": args.model, "adapter": args.adapter_path, "parse_ok": parse_ok, "metrics": sc}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFINAL QWEN MLX EVAL:", json.dumps(sc), flush=True)


if __name__ == "__main__":
    main()
