#!/usr/bin/env python3
"""Apples-to-apples A/B evaluation of 5-class vs bio_matn (B-MATN/I-MATN/O) models
using proper CRF Viterbi decoding on averaged log-marginals + transitions,
plus exact probability-fused 20-model blending (5-class + bio_matn).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from tagger_v2 import LinearChainCRF  # noqa: E402

TEST_PATH = ROOT / "data" / "tagger" / "v5_locked" / "test.jsonl"
RUNS_DIR = ROOT / "data" / "tagger" / "v5_locked" / "runs"


def load_run_crf(run_name: str, num_labels: int) -> tuple[dict[int, list[list[float]]], LinearChainCRF]:
    """Load average log_margs and averaged LinearChainCRF parameters across all 5 folds."""
    run_dir = RUNS_DIR / run_name
    fold_dirs = sorted(run_dir.glob("fold-*"))
    assert len(fold_dirs) == 5, f"Expected 5 folds in {run_dir}, got {len(fold_dirs)}"

    acc_lm: dict[int, list[list[float]]] = {}
    start = torch.zeros(num_labels)
    end = torch.zeros(num_labels)
    trans = torch.zeros(num_labels, num_labels)

    for fd in fold_dirs:
        pfile = fd / "test-predictions.jsonl"
        cfile = fd / "crf.json"
        cd = json.loads(cfile.read_text(encoding="utf-8"))
        start += torch.tensor(cd["start"])
        end += torch.tensor(cd["end"])
        trans += torch.tensor(cd["trans"])
        for line in pfile.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hid = int(r["hadith_id"])
            lm = r["log_margs"]
            if hid not in acc_lm:
                acc_lm[hid] = [[x for x in w] for w in lm]
            else:
                for i, w in enumerate(lm):
                    for c in range(num_labels):
                        acc_lm[hid][i][c] += w[c]

    n = len(fold_dirs)
    for hid in acc_lm:
        acc_lm[hid] = [[x / n for x in w] for w in acc_lm[hid]]
    crf = LinearChainCRF(num_labels)
    with torch.no_grad():
        crf.start_transitions.copy_(start / n)
        crf.end_transitions.copy_(end / n)
        crf.transitions.copy_(trans / n)
    return acc_lm, crf


def logsumexp2(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def logsumexp_list(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def project_5class_to_bio_log_margs(lm5: dict[int, list[list[float]]]) -> dict[int, list[list[float]]]:
    """Project 5-class log_margs (chain=0,link=1,matn=2,formula=3,comment=4) into 3-class BIO log_margs (O, B-MATN, I-MATN)."""
    out: dict[int, list[list[float]]] = {}
    eps = 1e-9
    for hid, seq in lm5.items():
        bio_seq: list[list[float]] = []
        for i, w in enumerate(seq):
            p_m = math.exp(w[2])
            p_o = max(1.0 - p_m, eps)
            # Split p_m into B-MATN vs I-MATN using previous word's P(matn)
            prev_pm = math.exp(seq[i - 1][2]) if i > 0 else 0.0
            p_b = max(p_m * (1.0 - prev_pm), eps)
            p_i = max(p_m * prev_pm, eps)
            z = p_o + p_b + p_i
            bio_seq.append([math.log(p_o / z), math.log(p_b / z), math.log(p_i / z)])
        out[hid] = bio_seq
    return out


def eval_crf_ensemble(
    gold: dict[int, list[bool]],
    components: list[tuple[float, dict[int, list[list[float]]], LinearChainCRF]],
    num_labels: int,
    matn_ids: set[int],
    name: str,
    save_path: Path | None = None,
) -> dict:
    w_sum = sum(w for w, _, _ in components)
    crf = LinearChainCRF(num_labels)
    with torch.no_grad():
        crf.start_transitions.zero_()
        crf.end_transitions.zero_()
        crf.transitions.zero_()
        for w, _, c in components:
            crf.start_transitions += (w / w_sum) * c.start_transitions
            crf.end_transitions += (w / w_sum) * c.end_transitions
            crf.transitions += (w / w_sum) * c.transitions

    exact = 0
    tp = fp = fn = 0
    ranked: list[tuple[float, bool, int]] = []
    out_rows = []
    for hid, gm in sorted(gold.items()):
        n_w = len(gm)
        avg = [[0.0] * num_labels for _ in range(n_w)]
        for w, lm, _ in components:
            seq = lm[hid]
            for i in range(n_w):
                for c in range(num_labels):
                    avg[i][c] += (w / w_sum) * seq[i][c]
        emis = torch.tensor([avg], dtype=torch.float32)
        mask = torch.ones((1, n_w), dtype=torch.bool)
        path = crf.viterbi_decode(emis, mask)[0]
        pred = [t in matn_ids for t in path]

        # Compute exact calibrated matn confidence (min per-word P(predicted matn/non-matn) from averaged marginals)
        confs = []
        for i, is_m in enumerate(pred):
            lse = logsumexp_list(avg[i])
            pm = sum(math.exp(avg[i][c] - lse) for c in matn_ids)
            confs.append(pm if is_m else (1.0 - pm))
        matn_conf = min(confs)

        ok = pred == gm
        if ok:
            exact += 1
        for g_i, p_i in zip(gm, pred):
            if g_i and p_i:
                tp += 1
            elif p_i and not g_i:
                fp += 1
            elif g_i and not p_i:
                fn += 1
        ranked.append((matn_conf, ok, hid))
        out_rows.append({"hadith_id": hid, "is_matn": pred, "matn_conf": round(matn_conf, 5)})

    n = len(gold)
    f1 = 100.0 * 2 * tp / max(2 * tp + fp + fn, 1)
    pct = 100.0 * exact / n
    ranked.sort(reverse=True)
    c70 = sum(x[1] for x in ranked[:210]) / 210 * 100
    c75 = sum(x[1] for x in ranked[:225]) / 225 * 100
    c80 = sum(x[1] for x in ranked[:240]) / 240 * 100
    c85 = sum(x[1] for x in ranked[:255]) / 255 * 100
    c90 = sum(x[1] for x in ranked[:270]) / 270 * 100
    print(
        f"{name:42s} | matn={exact:3d}/300 ({pct:5.2f}%) F1={f1:5.2f} | "
        f"70%={c70:6.2f} 75%={c75:6.2f} 80%={c80:6.2f} 85%={c85:6.2f} 90%={c90:6.2f}"
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")
    return {"exact": exact, "pct": pct, "f1": f1, "c70": c70, "c75": c75, "c80": c80, "c85": c85, "c90": c90}


def main() -> None:
    gold: dict[int, list[bool]] = {}
    for line in TEST_PATH.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        gold[int(r["hadith_id"])] = [l == "matn" for l in r["labels"]]

    cam5_lm, cam5_crf = load_run_crf("camelbert-ca-v5", 5)
    mod5_lm, mod5_crf = load_run_crf("aramodernbert-v5", 5)
    camb_lm, camb_crf = load_run_crf("camelbert-ca-v5-biomatn", 3)
    modb_lm, modb_crf = load_run_crf("aramodernbert-v5-biomatn", 3)

    print("=== APPLES-TO-APPLES CRF VITERBI EVALUATION (LOCKED AUDITED 300-ENTRY SCORECARD) ===")
    eval_crf_ensemble(gold, [(1.0, cam5_lm, cam5_crf)], 5, {2}, "5x CAMeLBERT-CA (5-class)")
    eval_crf_ensemble(gold, [(1.0, camb_lm, camb_crf)], 3, {1, 2}, "5x CAMeLBERT-CA (bio_matn)")
    eval_crf_ensemble(gold, [(1.0, mod5_lm, mod5_crf)], 5, {2}, "5x AraModernBert (5-class)")
    eval_crf_ensemble(gold, [(1.0, modb_lm, modb_crf)], 3, {1, 2}, "5x AraModernBert (bio_matn)")
    print("-" * 124)
    eval_crf_ensemble(gold, [(0.55, cam5_lm, cam5_crf), (0.45, mod5_lm, mod5_crf)], 5, {2}, "10-model 5-class ONLY (ens-v5)")
    eval_crf_ensemble(gold, [(0.55, camb_lm, camb_crf), (0.45, modb_lm, modb_crf)], 3, {1, 2}, "10-model bio_matn ONLY")
    print("-" * 124)

    # Project 5-class marginals into BIO space and decode with bio_matn's averaged CRF!
    cam5_bio = project_5class_to_bio_log_margs(cam5_lm)
    mod5_bio = project_5class_to_bio_log_margs(mod5_lm)
    avg_bio_crf = LinearChainCRF(3)
    with torch.no_grad():
        avg_bio_crf.start_transitions.copy_(0.55 * camb_crf.start_transitions + 0.45 * modb_crf.start_transitions)
        avg_bio_crf.end_transitions.copy_(0.55 * camb_crf.end_transitions + 0.45 * modb_crf.end_transitions)
        avg_bio_crf.transitions.copy_(0.55 * camb_crf.transitions + 0.45 * modb_crf.transitions)

    for w5, wb in [(0.60, 0.40), (0.50, 0.50), (0.40, 0.60)]:
        eval_crf_ensemble(
            gold,
            [
                (w5 * 0.55, cam5_bio, avg_bio_crf),
                (w5 * 0.45, mod5_bio, avg_bio_crf),
                (wb * 0.55, camb_lm, camb_crf),
                (wb * 0.45, modb_lm, modb_crf),
            ],
            3,
            {1, 2},
            f"20-model BLEND ({int(w5*100)}% 5-class + {int(wb*100)}% bio)",
            save_path=(RUNS_DIR / "ens-v5-20model" / "test-predictions.jsonl") if w5 == 0.50 else None,
        )


if __name__ == "__main__":
    main()
