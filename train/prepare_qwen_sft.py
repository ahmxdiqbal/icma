"""Prepare compact, structure-enriched JSONL datasets for local Qwen3.5 MLX LoRA
boundary segmentation (`mlx_lm lora --mask-prompt`).

Format:
- Input: book, hadith type, chain summaries (with [صحابي]), and word-indexed text
  with inline structural tags ([S] Companion/top narrator, [N] chain narrator,
  [X] external narrator, [K]...[/K] hadith-kg matn span, [Q] Quran verse, ﷺ, :).
- Output: compact JSON segment starts [[0,"chain"],[7,"link"],[11,"matn"]]
  (~15-30 output tokens; zero Arabic copying; deterministic mapping to word labels).
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline" / "src"))

from icma.arabic import is_diacritic  # noqa: E402
from icma.segments import words  # noqa: E402

DB_PATH = ROOT / "data" / "raw" / "hadith-kg" / "hadith-kg.db"
V2_DIR = ROOT / "data" / "tagger" / "v2"
OUT_DIR = ROOT / "data" / "tagger" / "qwen_sft"

TYPE_AR = {0: "قدسي", 1: "مرفوع", 2: "موقوف", 3: "مقطوع"}


def _plain(text: str) -> str:
    return "".join(ch for ch in text if not is_diacritic(ch))


def labels_to_segments(labels: list[str]) -> list[list[object]]:
    segs: list[list[object]] = []
    for i, lab in enumerate(labels):
        if not segs or segs[-1][1] != lab:
            segs.append([i, lab])
    return segs


RULES_HINT = (
    "Rules: "
    "(1) chain=narrators, transmission words, ح, Companion blessings (رضي الله عنه), "
    "questions/scene-setting stories before the Companion's words, and cited new chains in comments. "
    "(2) link=bridge from last narrator to Prophet (قال رسول الله ﷺ, addressee like لأبي ذر, "
    "setting like ذات يوم ونحن عنده, كان النبي ﷺ يقول, verse topic); bare رأيت رسول الله starts matn. "
    "(3) matn=Prophet's or Companion's words/story and quoted wording after a formula. "
    "(4) formula=collector wording links (بهذا الإسناد، مثله، نحوه، بمعناه، واللفظ لفلان، وزاد، ولم يقل). "
    "(5) comment=collector/post-Companion narrator remarks, grading, glosses, and back-references to entry chains. "
    "Tags: <S>=Companion/top narrator, <N>=entry chain narrator, <X>=external narrator, <K>=hadith-kg matn span."
)


def format_entry_prompt(row: dict) -> str:
    text_ar: str = row["text_ar"]
    found = words(text_ar)
    feats: list[list[float]] = row["word_feats"]
    n = len(found)

    # Identify hadith-kg matn span boundaries from word_feats[:, 18]
    kg_indices = [i for i, f in enumerate(feats) if f[18] > 0.5]
    kg_start = min(kg_indices) if kg_indices else -1
    kg_end = max(kg_indices) if kg_indices else -1

    parts: list[str] = []
    prev_role = ""
    for i, w in enumerate(found):
        if i == kg_start:
            parts.append("<K>")
        f = feats[i]
        surface = _plain(text_ar[w.span.start : w.span.end])
        if f[3] > 0.5 or f[4] > 0.5:
            role = "S"
        elif f[7] > 0.5:
            role = "N"
        elif f[8] > 0.5:
            role = "X"
        else:
            role = ""

        if role != prev_role:
            if prev_role:
                parts.append(f"</{prev_role}>")
            if role:
                parts.append(f"<{role}>")
            prev_role = role

        after_gap = text_ar[w.span.end : found[i + 1].span.start] if i + 1 < n else text_ar[w.span.end :]
        punct = ""
        if "\ufdfa" in after_gap:
            punct += "ﷺ"
        if ":" in after_gap:
            punct += ":"
        elif "،" in after_gap:
            punct += "،"
        elif "." in after_gap:
            punct += "."

        parts.append(f"{i}:{surface}{punct}")
        if i == kg_end:
            if prev_role:
                parts.append(f"</{prev_role}>")
                prev_role = ""
            parts.append("</K>")
    if prev_role:
        parts.append(f"</{prev_role}>")

    chains = row.get("chains", [])
    tops = []
    for ch in chains:
        if ch["narrators"]:
            t = ch["narrators"][-1]
            if t not in tops:
                tops.append(t)
    top_str = "؛ ".join(tops[:4]) if tops else "-"

    type_name = TYPE_AR.get(int(row["type_no"]), str(row["type_no"]))
    user_msg = (
        f"Book: {row['book_name']} | Type: {type_name} | Chains: {len(chains)} | Top: {top_str} | Words: 0..{n - 1}\n"
        + " ".join(parts)
        + "\nJSON [[start_idx,label],...]:"
    )
    return user_msg


def make_record(row: dict) -> dict:
    prompt = format_entry_prompt(row)
    segs = labels_to_segments(row["labels"])
    completion = json.dumps(segs, ensure_ascii=False, separators=(",", ":"))
    return {
        "hadith_id": row["hadith_id"],
        "n_words": len(row["labels"]),
        "fold": row.get("fold", -1),
        "prompt": prompt,
        "completion": completion,
    }


def write_split(path: Path, records: list[dict], include_meta: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            obj = r if include_meta else {"prompt": r["prompt"], "completion": r["completion"]}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    train_rows = [json.loads(l) for l in (V2_DIR / "train.jsonl").open(encoding="utf-8")]
    test_rows = [json.loads(l) for l in (V2_DIR / "test.jsonl").open(encoding="utf-8")]

    tr_recs = [make_record(r) for r in train_rows]
    te_recs = [make_record(r) for r in test_rows]

    # Fold 0 held out as valid for dev tuning
    f0_train = [r for r in tr_recs if r["fold"] != 0]
    f0_valid = [r for r in tr_recs if r["fold"] == 0]
    write_split(OUT_DIR / "fold0" / "train.jsonl", f0_train)
    write_split(OUT_DIR / "fold0" / "valid.jsonl", f0_valid)
    write_split(OUT_DIR / "fold0" / "test.jsonl", te_recs)

    # 90/10 split (first half of fold0 entries as valid, rest of fold0 added to train — group-disjoint
    # because fold0 is already group-disjoint from folds 1..4; split fold0 by group_id!)
    f0_groups: dict[str, list[dict]] = {}
    for row, rec in zip(train_rows, tr_recs, strict=True):
        if rec["fold"] != 0:
            continue
        gk = f"g_{row['group_id']}" if row["group_id"] is not None else f"h_{row['hadith_id']}"
        f0_groups.setdefault(gk, []).append(rec)
    s90_valid: list[dict] = []
    s90_extra: list[dict] = []
    for idx_g, gk in enumerate(sorted(f0_groups)):
        if len(s90_valid) < 158:
            s90_valid.extend(f0_groups[gk])
        else:
            s90_extra.extend(f0_groups[gk])
    s90_train = f0_train + s90_extra
    write_split(OUT_DIR / "split90" / "train.jsonl", s90_train)
    write_split(OUT_DIR / "split90" / "valid.jsonl", s90_valid)
    write_split(OUT_DIR / "split90" / "test.jsonl", te_recs)
    write_split(OUT_DIR / "split90" / "meta_valid.jsonl", s90_valid, include_meta=True)

    # Full 1,583 train
    write_split(OUT_DIR / "full" / "train.jsonl", tr_recs)
    write_split(OUT_DIR / "full" / "valid.jsonl", te_recs[:1])
    write_split(OUT_DIR / "meta_train.jsonl", tr_recs, include_meta=True)
    write_split(OUT_DIR / "meta_test.jsonl", te_recs, include_meta=True)

    max_chars = max(len(r["prompt"]) for r in tr_recs + te_recs)
    p99_chars = sorted(len(r["prompt"]) for r in tr_recs + te_recs)[int(0.99 * (len(tr_recs) + len(te_recs)))]
    print(f"Prepared Qwen SFT: fold0 tr={len(f0_train)} va={len(f0_valid)} | split90 tr={len(s90_train)} va={len(s90_valid)} | test={len(te_recs)}")
    print(f"Prompt char length: p99={p99_chars}, max={max_chars}")


if __name__ == "__main__":
    main()
