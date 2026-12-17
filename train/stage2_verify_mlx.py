"""Stage-2 Local Qwen3.5-9B-MLX-4bit Surgical Boundary Verifier.

Takes fast Stage-1 multi-encoder CRF predictions and runs 9.4B local Qwen3.5-9B-MLX-4bit
ONLY on uncertain entries (matn_conf < tau) or entries with structural risk cues (e.g.,
a narrative setup before a Prophetic link, or a post-Companion narrator remark inside matn).

Instead of generating all segments from scratch (which risks skipping middle chains),
Stage-2 inspects Stage-1's exact numbered spans and outputs either:
  {"action": "keep"}
or
  {"action": "edit", "edits": [[start_idx, end_idx, "new_label"], ...]}
where start_idx..end_idx are inclusive word indices.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_eval import simplify_comment_tail  # noqa: E402
from tagger_v2 import LABELS, score_predictions  # noqa: E402

VALID_LABELS = set(LABELS)
TYPE_AR = {0: "قدسي", 1: "مرفوع", 2: "موقوف", 3: "مقطوع"}

SYSTEM_RUBRIC = """You are an expert Arabic hadith scholar verifying word-level segmentation of a hadith entry.
Labels: chain, link, matn, formula, comment.

Exact boundary rules (follow strictly):
1. CHAIN: Narrator chains, transmission words, ح, Companion blessings (رضي الله عنه), AND any scene-setting story, question, visit, or letter by a narrator BEFORE the Companion delivers the report (e.g. "لما قدم ابن عباس البصرة...", "كنت عند ابن عمر فسأله رجل...", "سألت الزهري...", "قام عمر بمنى فسأل...", "بت ليلة عند المأمون..."). The final "قال/فقال" introducing the Companion's words is link; matn starts at the Companion's actual words.
2. LINK: Words bridging the last narrator to the Prophet just before matn: "قال: قال رسول الله ﷺ", the addressee spoken to (e.g. "لأبي ذر", "للأنصار"), and short time/place settings right before the Prophet's speech (e.g. "ذات يوم ونحن عنده", "إذا انصرف من الصلاة", "كان رسول الله ﷺ يقول"). Exception: eyewitness phrasing like "رأيت رسول الله ﷺ ..." starts matn at "رأيت".
3. MATN: The Prophet's words/actions, the Companion's own report/story, and a second wording quoted after a formula.
4. FORMULA: Collector wording-comparison phrases ("بهذا الإسناد", "مثله", "بمثله", "نحوه", "بمعناه", "واللفظ لفلان", "وزاد", "ولم يقل ...", "الحديث").
5. COMMENT: Collector grading/takhrij, vocabulary glosses at the end (e.g. "والرمة: العظام"), AND any closing remark/doubt/explanation spoken AFTER the hadith by a narrator who is AFTER the Companion (not marked [صحابي], e.g. "قال الحسن...", "قال قتادة...", "قال حميد...", "قال ابن جريج..."). A Companion's own closing words stay matn.

Conservative rule: Stage-1 is right ~88% of the time. Keep Stage-1 UNLESS you spot a clear violation of Rules 1-5 (especially a missed scene-setting story, a missed post-Companion remark/gloss, a missed addressee/setting in link, or a missed formula).

Reply with ONLY one JSON object (no markdown), putting a brief 1-sentence reason first:
{"reason":"brief check of Rules 1-5","action":"keep"}
OR
{"reason":"brief explanation of rule violation","action":"edit","edits":[[start_idx,end_idx,"label"],...]}
where start_idx and end_idx are INCLUSIVE word indices."""


def to_spans(labels: list[str], words: list[str]) -> list[tuple[int, int, str, str]]:
    segs: list[list] = []
    for i, lab in enumerate(labels):
        if not segs or segs[-1][1] != lab:
            segs.append([i, lab, []])
        segs[-1][2].append(f"{i}:{words[i]}")
    return [(s[0], s[0] + len(s[2]) - 1, s[1], " ".join(s[2])) for s in segs]


def has_structural_risk(row: dict, pred_labels: list[str]) -> bool:
    """Flag high-confidence entries that still look like a missed scene-story or post-matn narrator."""
    words: list[str] = row["words"]
    feats: list[list[float]] = row["word_feats"]
    n = len(words)
    matn_idx = [i for i, l in enumerate(pred_labels) if l == "matn"]
    if not matn_idx:
        return False
    m0, m1 = matn_idx[0], matn_idx[-1]
    # Risk 1: A Sahabi/top narrator mention OR a mid-chain narrator mention appears INSIDE matn
    for i in range(m0, m1 + 1):
        # Post-Companion mid-chain narrator inside second half of matn (possible missed Ruling 3B comment!)
        if i > m0 + 3 and feats[i][5] > 0.5 and feats[i][3] < 0.5:
            return True
        # Prophet ﷺ appears well inside matn (>8 words after m0) -> possible missed scene-setting story!
        if i > m0 + 8 and feats[i][23] > 0.5 and i < m0 + 45:
            # Check if a قال/فقال/يقول precedes or follows nearby
            window = words[max(m0, i - 4) : min(n, i + 5)]
            if any(w in ("قال", "فقال", "يقول", "سمعت") for w in window):
                return True
    # Risk 2: hadith-kg's matn_start is strictly AFTER Stage-1's matn start by >= 5 words
    kg_idx = [i for i, f in enumerate(feats) if f[18] > 0.5]
    if kg_idx and (min(kg_idx) - m0) >= 5:
        return True
    return False


def build_prompt(row: dict, pred_labels: list[str], matn_conf: float) -> str:
    chains = row.get("chains", [])
    chain_lines = []
    for idx, ch in enumerate(chains[:4], 1):
        chain_lines.append(f"C{idx}: " + " -> ".join(ch["narrators"]))
    type_name = TYPE_AR.get(int(row["type_no"]), str(row["type_no"]))
    spans = to_spans(pred_labels, row["words"])
    span_lines = [f"[{a}..{b}] {lab}: {txt}" for a, b, lab, txt in spans]
    return (
        f"Book: {row['book_name']} | Type: {type_name} | Stage-1 matn_conf: {matn_conf:.3f}\n"
        + ("Chains:\n" + "\n".join(chain_lines) + "\n" if chain_lines else "")
        + "Stage-1 segmentation (word_idx:word):\n"
        + "\n".join(span_lines)
        + "\nCheck Rules 1-5 and return ONLY JSON."
    )


def parse_decision(raw: str, n_words: int) -> tuple[str, list[tuple[int, int, str]], bool]:
    cleaned = raw.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return "keep", [], False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return "keep", [], False
    action = obj.get("action", "keep")
    if action != "edit":
        return "keep", [], True
    edits_raw = obj.get("edits", [])
    if not isinstance(edits_raw, list):
        return "keep", [], False
    edits: list[tuple[int, int, str]] = []
    for item in edits_raw:
        if (
            isinstance(item, list)
            and len(item) == 3
            and isinstance(item[0], int)
            and isinstance(item[1], int)
            and isinstance(item[2], str)
            and item[2] in VALID_LABELS
        ):
            a = max(0, min(item[0], n_words - 1))
            b = max(a, min(item[1], n_words - 1))
            edits.append((a, b, item[2]))
    return ("edit" if edits else "keep"), edits, True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    p.add_argument("--data", type=Path, required=True, help="v3 test.jsonl or train.jsonl")
    p.add_argument("--stage1", type=Path, required=True, help="ensemble_eval.py output jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tau", type=float, default=0.985, help="verify entries with matn_conf < tau")
    p.add_argument("--use-risk-trigger", action="store_true")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--max-tokens", type=int, default=400)
    args = p.parse_args()

    rows = {int(r["hadith_id"]): r for r in (json.loads(l) for l in args.data.open(encoding="utf-8"))}
    s1 = {int(r["hadith_id"]): r for r in (json.loads(l) for l in args.stage1.open(encoding="utf-8"))}
    ref = {hid: r["labels"] for hid, r in rows.items()}

    to_verify: list[int] = []
    for hid in sorted(rows):
        mc = float(s1[hid].get("matn_conf", s1[hid].get("conf", 0.0)))
        if mc < args.tau or (args.use_risk_trigger and has_structural_risk(rows[hid], s1[hid]["labels"])):
            to_verify.append(hid)

    s1_preds = {hid: list(s1[hid]["labels"]) for hid in rows}
    sc1 = score_predictions(ref, s1_preds)
    print(f"Stage-1 baseline: matn={sc1['matn_exact']:.2f}% ent={sc1['entries']:.2f}% w={sc1['words']:.2f}%", flush=True)
    print(f"Selected {len(to_verify)}/{len(rows)} entries for Stage-2 ({args.model}, thinking={args.enable_thinking})", flush=True)

    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    final_preds = {hid: list(labs) for hid, labs in s1_preds.items()}
    edit_logs: list[dict] = []
    n_edited = n_parse_ok = 0
    started = time.time()

    for idx, hid in enumerate(to_verify):
        r = rows[hid]
        mc = float(s1[hid].get("matn_conf", s1[hid].get("conf", 0.0)))
        user_msg = build_prompt(r, s1_preds[hid], mc)
        chat_prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_RUBRIC},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
        raw = generate(
            model,
            tokenizer,
            prompt=chat_prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        action, edits, ok = parse_decision(raw, len(r["words"]))
        n_parse_ok += int(ok)
        if action == "edit":
            n_edited += 1
            updated = list(s1_preds[hid])
            for a, b, lab in edits:
                for wi in range(a, b + 1):
                    updated[wi] = lab
            final_preds[hid] = updated
            edit_logs.append({"hadith_id": hid, "matn_conf": mc, "edits": edits, "raw": raw.strip()})

        if (idx + 1) % 20 == 0 or idx + 1 == len(to_verify):
            sc_cur = score_predictions(ref, final_preds)
            print(
                f"[{idx + 1}/{len(to_verify)}] {time.time() - started:.0f}s | "
                f"parse_ok={n_parse_ok}/{idx + 1} edited={n_edited} | "
                f"matn={sc_cur['matn_exact']:.2f}% ent={sc_cur['entries']:.2f}% w={sc_cur['words']:.2f}%",
                flush=True,
            )

    sc2 = score_predictions(ref, final_preds)
    s_ref = {h: simplify_comment_tail(v) for h, v in ref.items()}
    s_p1 = {h: simplify_comment_tail(v) for h, v in s1_preds.items()}
    s_p2 = {h: simplify_comment_tail(v) for h, v in final_preds.items()}
    sc1_s = score_predictions(s_ref, s_p1)
    sc2_s = score_predictions(s_ref, s_p2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for hid in sorted(final_preds):
            f.write(json.dumps({"hadith_id": hid, "labels": final_preds[hid]}) + "\n")
    args.out.with_suffix(".edits.json").write_text(
        json.dumps({"stage1": sc1, "stage2": sc2, "stage1_simp": sc1_s, "stage2_simp": sc2_s, "edits": edit_logs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== STAGE-1 vs STAGE-1+STAGE-2 ===", flush=True)
    print(f"Stage-1 frozen   : matn={sc1['matn_exact']:.2f}% ent={sc1['entries']:.2f}% (simp={sc1_s['entries']:.2f}%) w={sc1['words']:.2f}%", flush=True)
    print(f"Stage-1+2 frozen : matn={sc2['matn_exact']:.2f}% ent={sc2['entries']:.2f}% (simp={sc2_s['entries']:.2f}%) w={sc2['words']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
