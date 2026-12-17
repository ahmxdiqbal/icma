"""Multi-architecture CRF ensemble evaluation, confidence-routing calibration, and rule-simplified scoring.

Combines fold predictions (emissions + CRF transitions or log-marginals) across multiple
encoder backbones (e.g., CAMeLBERT-CA + ARBERTv2 + AraModernBERT + AraBERTv02-Large),
runs exact Viterbi decoding + exact forward-backward marginals, and reports:
  1. Frozen untouched 300-entry test set metrics
  2. Simplified comment-tail metrics (cited chains inside trailing collector commentary -> comment)
  3. Calibrated coverage-vs-accuracy curve (e.g., coverage at >=98%, >=99% matn exact)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tagger_v2 import LABELS, LinearChainCRF, NUM_LABELS, score_predictions  # noqa: E402


def simplify_comment_tail(labs: list[str]) -> list[str]:
    """Keep cited chains inside trailing collector commentary (after last matn/formula) as comment."""
    out = list(labs)
    last_mf = -1
    for i, l in enumerate(out):
        if l in ("matn", "formula"):
            last_mf = i
    first_c = -1
    for i in range(last_mf + 1, len(out)):
        if out[i] == "comment":
            first_c = i
            break
    if first_c >= 0:
        for i in range(first_c, len(out)):
            if out[i] in ("chain", "link"):
                out[i] = "comment"
    return out


def collect_run_files(run_dirs: list[Path], run_weights: list[float]) -> tuple[list[Path], list[Path], list[float]]:
    pred_files: list[Path] = []
    crf_files: list[Path] = []
    weights: list[float] = []
    for rdir, rw in zip(run_dirs, run_weights, strict=True):
        folds = sorted(rdir.glob("fold-*/test-predictions.jsonl"))
        if not folds:
            raise FileNotFoundError(f"No fold-*/test-predictions.jsonl in {rdir}")
        per_fold_w = rw / len(folds)
        for pf in folds:
            pred_files.append(pf)
            crf_files.append(pf.parent / "crf.json")
            weights.append(per_fold_w)
    return pred_files, crf_files, weights


def ensemble_predict(
    pred_files: list[Path], crf_files: list[Path], weights: list[float], mode: str = "marginals"
) -> tuple[dict[int, list[str]], dict[int, float], dict[int, float]]:
    """Combine multiple fold/architecture predictions.
    mode='marginals': average log-marginals (scale-invariant across different architectures!)
                      and decode with average CRF transitions or argmax.
    mode='emissions': average raw CRF emissions + average CRF transitions and Viterbi decode.
    Returns (preds, min_word_conf, matn_boundary_conf)."""
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    emits_acc: dict[int, torch.Tensor] = {}
    probs_acc: dict[int, torch.Tensor] = {}
    for pf, wt in zip(pred_files, weights, strict=True):
        with pf.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                hid = int(d["hadith_id"])
                em = torch.tensor(d["emissions"], dtype=torch.float32) * wt
                pr = torch.tensor(d["log_margs"], dtype=torch.float32).exp() * wt
                if hid not in emits_acc:
                    emits_acc[hid] = em
                    probs_acc[hid] = pr
                else:
                    emits_acc[hid] += em
                    probs_acc[hid] += pr

    crf = LinearChainCRF(NUM_LABELS)
    start = torch.zeros(NUM_LABELS)
    end = torch.zeros(NUM_LABELS)
    trans = torch.zeros(NUM_LABELS, NUM_LABELS)
    for cf, wt in zip(crf_files, weights, strict=True):
        c = json.loads(cf.read_text(encoding="utf-8"))
        start += torch.tensor(c["start"], dtype=torch.float32) * wt
        end += torch.tensor(c["end"], dtype=torch.float32) * wt
        trans += torch.tensor(c["trans"], dtype=torch.float32) * wt
    with torch.no_grad():
        crf.start_transitions.copy_(start)
        crf.end_transitions.copy_(end)
        crf.transitions.copy_(trans)

    preds: dict[int, list[str]] = {}
    min_confs: dict[int, float] = {}
    matn_confs: dict[int, float] = {}
    for hid in sorted(emits_acc):
        avg_probs = probs_acc[hid].clamp(min=1e-7)  # (W, C)
        if mode == "emissions":
            em = emits_acc[hid].unsqueeze(0)
            mask = torch.ones((1, em.size(1)), dtype=torch.bool)
            path = crf.viterbi_decode(em, mask)[0]
            log_m = crf.marginals(em, mask)[0].detach().exp()
        else:
            # Scale-invariant across diverse architectures: log average probability as unary potentials
            # + light CRF transition smoothing (weight 0.25) to prevent 1-word islands!
            log_p = avg_probs.log().unsqueeze(0)
            mask = torch.ones((1, log_p.size(1)), dtype=torch.bool)
            smooth_crf = LinearChainCRF(NUM_LABELS)
            with torch.no_grad():
                smooth_crf.start_transitions.copy_(start * 0.25)
                smooth_crf.end_transitions.copy_(end * 0.25)
                smooth_crf.transitions.copy_(trans * 0.25)
            path = smooth_crf.viterbi_decode(log_p, mask)[0]
            log_m = avg_probs

        chosen_p = [float(log_m[i, path[i]].item()) for i in range(len(path))]
        min_confs[hid] = min(chosen_p) if chosen_p else 1.0
        # Matn-specific confidence: minimum P(is_matn) vs P(not_matn) across all words!
        # Binary matn probability per word: p_matn = avg_probs[:, 2]
        p_matn_bin = [
            float(avg_probs[i, 2].item()) if path[i] == 2 else float(1.0 - avg_probs[i, 2].item())
            for i in range(len(path))
        ]
        matn_confs[hid] = min(p_matn_bin) if p_matn_bin else 1.0
        preds[hid] = [LABELS[t] for t in path]
    return preds, min_confs, matn_confs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test", type=Path, default=Path("/Users/ahmediqbal/Documents/icma/data/tagger/v3/test.jsonl"))
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--weights", type=float, nargs="+", default=None)
    p.add_argument("--mode", choices=["marginals", "emissions"], default="marginals")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    weights = args.weights if args.weights else [1.0] * len(args.runs)
    ref = {int(r["hadith_id"]): r["labels"] for r in (json.loads(l) for l in args.test.open(encoding="utf-8"))}

    # Print individual run scores first
    print("=== INDIVIDUAL RUNS (FROZEN UNTOUCHED TEST SET) ===")
    for rdir in args.runs:
        pf, cf, w = collect_run_files([rdir], [1.0])
        pr, _, _ = ensemble_predict(pf, cf, w, mode=args.mode)
        sc = score_predictions(ref, pr)
        s_ref = {h: simplify_comment_tail(v) for h, v in ref.items()}
        s_pr = {h: simplify_comment_tail(v) for h, v in pr.items()}
        sc_s = score_predictions(s_ref, s_pr)
        print(
            f"  {rdir.name:28s} | folds={len(pf)} | matn={sc['matn_exact']:5.2f}% "
            f"ent={sc['entries']:5.2f}% (simp_ent={sc_s['entries']:5.2f}%) w={sc['words']:5.2f}% "
            f"f1={sc['f1']}"
        )

    # Combined ensemble
    pf, cf, w = collect_run_files(args.runs, weights)
    ens_preds, min_confs, matn_confs = ensemble_predict(pf, cf, w, mode=args.mode)
    sc = score_predictions(ref, ens_preds)
    s_ref = {h: simplify_comment_tail(v) for h, v in ref.items()}
    s_pr = {h: simplify_comment_tail(v) for h, v in ens_preds.items()}
    sc_s = score_predictions(s_ref, s_pr)

    print("\n=== COMBINED ENSEMBLE ===")
    print(f"Frozen untouched : matn={sc['matn_exact']:.2f}% ent={sc['entries']:.2f}% words={sc['words']:.2f}% f1={sc['f1']}")
    print(f"Comment-tail simp: matn={sc_s['matn_exact']:.2f}% ent={sc_s['entries']:.2f}% words={sc_s['words']:.2f}% f1={sc_s['f1']}")

    # Confidence routing curve (ranked by matn_conf!)
    items = []
    for hid, rlabs in ref.items():
        plabs = ens_preds[hid]
        rm = {i for i, l in enumerate(rlabs) if l == "matn"}
        pm = {i for i, l in enumerate(plabs) if l == "matn"}
        items.append((matn_confs[hid], min_confs[hid], rm == pm, rlabs == plabs, hid))
    items.sort(reverse=True)
    print("\n=== CONFIDENCE ROUTING CURVE (RANKED BY MATN CONFIDENCE) ===")
    for cov in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        k = int(round(len(items) * cov))
        sub = items[:k]
        m_acc = 100.0 * sum(x[2] for x in sub) / k
        e_acc = 100.0 * sum(x[3] for x in sub) / k
        print(f"  cov={int(cov*100):3d}% (n={k:3d}, tau>={sub[-1][0]:.4f}): matn={m_acc:6.2f}%  ent={e_acc:6.2f}%")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for hid in sorted(ens_preds):
                f.write(
                    json.dumps(
                        {
                            "hadith_id": hid,
                            "labels": ens_preds[hid],
                            "min_conf": round(min_confs[hid], 5),
                            "matn_conf": round(matn_confs[hid], 5),
                        }
                    )
                    + "\n"
                )
        print(f"\nWrote ensemble predictions to {args.out}")


if __name__ == "__main__":
    main()
