#!/usr/bin/env python3
"""Knowledge Distillation Worker: 5x CAMeLBERT-CA v6 Teacher -> 1x Single CAMeLBERT-CA Student.

Runs end-to-end on a single GPU (bf16 mixed precision + fp32 exact Linear-Chain CRF):
  1. Loads the 5 fold checkpoints of `camelbert-ca-v6-biomatn` and computes exact 5-fold ensemble
     Viterbi sequences, exact ensemble CRF per-word marginal distributions, and averaged emissions
     across all ~36,000 leak-free unlabeled hadiths from `distill_pool_36k.jsonl.gz`.
  2. Filters to clean/informative Teacher predictions (`entry_conf >= 0.65`) while retaining
     soft uncertainty probabilities on boundary words (`0.65..0.95`).
  3. Splits `v6_r2/train.jsonl` (2,389 gold entries) into 92% Gold Train (2,199 entries across all 5 folds,
     upsampled 3x/epoch) + 8% Stratified Gold Dev Gate (190 entries, group-disjoint) for strictly leak-free
     epoch & Weight-EMA checkpoint selection (0% peeking at `test.jsonl`).
  4. Trains ONE single `CAMeLBERT-CA` Student (`HadithCRFTagger`, 421 MB) with joint loss:
       - Gold batches:      1.00 * exact CRF sequence NLL
       - Unlabeled batches: 0.45 * CRF sequence NLL (Teacher Viterbi)
                          + 0.40 * differentiable CRF marginal soft cross-entropy
                          + 0.15 * T^2 emission KL divergence (T=2.0)
  5. Saves drop-in `best.pt`, `crf.json`, `test-predictions.jsonl`, and `summary.json`.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

import tagger_v2 as tv2


@dataclass(slots=True)
class DistillWindow:
    piece_ids: list[int]
    piece_feats: list[list[float]]
    word_first: list[int]
    word_last: list[int]
    word_feats: list[list[float]]
    hard_tags: list[int]
    soft_probs: list[list[float]]
    soft_emits: list[list[float]]
    is_gold: bool


def read_pool_gz(path: Path) -> list[tv2.EntryV2]:
    out: list[tv2.EntryV2] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(
                tv2.EntryV2(
                    hadith_id=int(d["hadith_id"]),
                    tokens=d["tokens"],
                    word_at=d["word_at"],
                    labels=[],
                    word_feats=d["word_feats"],
                    fold=-1,
                    group_id=d.get("group_id"),
                )
            )
    return out


def split_gold_train_dev(
    all_gold: list[tv2.EntryV2], dev_target: int = 190, seed: int = 20261215
) -> tuple[list[tv2.EntryV2], list[tv2.EntryV2]]:
    """Hold out ~8% stratified across the 5 original folds (respecting group_id) as a pure Dev Gate."""
    rng = random.Random(seed)
    by_fold_groups: dict[int, dict[Any, list[tv2.EntryV2]]] = defaultdict(lambda: defaultdict(list))
    for idx, e in enumerate(all_gold):
        gkey = ("g", e.group_id) if e.group_id is not None else ("u", idx)
        by_fold_groups[e.fold][gkey].append(e)

    per_fold_quota = dev_target // 5
    dev_ids: set[int] = set()
    for f in sorted(by_fold_groups):
        groups = list(by_fold_groups[f].values())
        rng.shuffle(groups)
        picked_f = 0
        for grp in groups:
            if picked_f + len(grp) <= per_fold_quota + 2:
                for e in grp:
                    dev_ids.add(e.hadith_id)
                picked_f += len(grp)
            if picked_f >= per_fold_quota:
                break

    tr = [e for e in all_gold if e.hadith_id not in dev_ids]
    va = [e for e in all_gold if e.hadith_id in dev_ids]
    return tr, va


@torch.no_grad()
def score_pool_with_teacher(
    teacher_dir: Path,
    model_name: str,
    pool_entries: list[tv2.EntryV2],
    pool_windows: list[tv2.WindowV2],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    dev: torch.device,
) -> tuple[dict[int, list[int]], dict[int, list[list[float]]], dict[int, list[list[float]]], dict[int, float]]:
    t0 = time.time()
    teachers: list[tv2.HadithCRFTagger] = []
    crf_ens = tv2.LinearChainCRF(tv2.NUM_LABELS)
    start_acc = torch.zeros(tv2.NUM_LABELS)
    end_acc = torch.zeros(tv2.NUM_LABELS)
    trans_acc = torch.zeros(tv2.NUM_LABELS, tv2.NUM_LABELS)

    for f in range(5):
        ckpt_path = teacher_dir / f"fold-{f}" / "best.pt"
        assert ckpt_path.exists(), f"Missing teacher checkpoint: {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = tv2.HadithCRFTagger(
            model_name,
            feat_dim=42,
            use_feats=True,
            use_crf=True,
            gru_hidden=int(ckpt.get("gru_hidden", 256)),
        )
        m.load_state_dict(ckpt["state_dict"])
        m.to(dev)
        m.eval()
        teachers.append(m)
        assert m.crf is not None
        start_acc += m.crf.start_transitions.detach().cpu() / 5.0
        end_acc += m.crf.end_transitions.detach().cpu() / 5.0
        trans_acc += m.crf.transitions.detach().cpu() / 5.0

    crf_ens.start_transitions.copy_(start_acc)
    crf_ens.end_transitions.copy_(end_acc)
    crf_ens.transitions.copy_(trans_acc)
    crf_ens.to(dev)

    eval_batches = tv2.make_dynamic_batches(pool_windows, max_tokens=4096, max_batch=32, shuffle=False, seed=0)
    print(
        f"[Teacher] Scoring {len(pool_entries):,} entries ({len(pool_windows):,} windows, {len(eval_batches):,} batches) across 5 folds...",
        flush=True,
    )

    best_tag: dict[tuple[int, int], tuple[int, int]] = {}
    best_prob: dict[tuple[int, int], tuple[int, list[float]]] = {}
    best_emit: dict[tuple[int, int], tuple[int, list[float]]] = {}
    use_bf16 = dev.type == "cuda"

    for b_idx, group in enumerate(eval_batches):
        batch = tv2.collate_windows(group, bos_id, eos_id, pad_id)
        batch_dev = {kk: vv.to(dev) for kk, vv in batch.items()}
        mask = batch_dev["word_mask"]

        em_sum = None
        for m in teachers:
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    em = m.forward_emissions(batch_dev).float()
            else:
                em = m.forward_emissions(batch_dev).float()
            em_sum = em if em_sum is None else (em_sum + em)
        assert em_sum is not None
        em_avg = em_sum / 5.0

        paths = crf_ens.viterbi_decode(em_avg, mask)
        probs = crf_ens.marginals(em_avg, mask).exp().cpu().tolist()
        emits_cpu = em_avg.cpu().tolist()

        for b, w in enumerate(group):
            w_len = len(w.word_indices)
            for pos in range(w_len):
                gw = w.word_indices[pos]
                edge = min(pos, w_len - 1 - pos)
                key = (w.hadith_id, gw)
                if key not in best_tag or edge > best_tag[key][0]:
                    best_tag[key] = (edge, int(paths[b][pos]))
                    best_prob[key] = (edge, probs[b][pos])
                    best_emit[key] = (edge, emits_cpu[b][pos])

        if (b_idx + 1) % 300 == 0 or b_idx + 1 == len(eval_batches):
            print(f"  [Teacher] {b_idx + 1}/{len(eval_batches)} batches ({time.time() - t0:.1f}s)", flush=True)

    t_tags: dict[int, list[int]] = {}
    t_probs: dict[int, list[list[float]]] = {}
    t_emits: dict[int, list[list[float]]] = {}
    t_confs: dict[int, float] = {}

    for e in pool_entries:
        hid = e.hadith_id
        n_w = len(e.word_at)
        tags_e = [best_tag[(hid, i)][1] for i in range(n_w)]
        probs_e = [best_prob[(hid, i)][1] for i in range(n_w)]
        emits_e = [best_emit[(hid, i)][1] for i in range(n_w)]
        conf_e = min((probs_e[i][tags_e[i]] for i in range(n_w)), default=1.0)
        t_tags[hid] = tags_e
        t_probs[hid] = probs_e
        t_emits[hid] = emits_e
        t_confs[hid] = conf_e

    del teachers
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return t_tags, t_probs, t_emits, t_confs


def collate_distill(
    group: list[DistillWindow], bos_id: int, eos_id: int, pad_id: int
) -> dict[str, torch.Tensor]:
    max_t = max(len(w.piece_ids) for w in group) + 2
    max_w = max(len(w.word_first) for w in group)
    bsz = len(group)
    feat_dim = len(group[0].word_feats[0])
    num_c = tv2.NUM_LABELS

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    piece_feats = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)

    word_first = torch.zeros((bsz, max_w), dtype=torch.long)
    word_last = torch.zeros((bsz, max_w), dtype=torch.long)
    word_feats = torch.zeros((bsz, max_w, feat_dim), dtype=torch.float32)
    word_mask = torch.zeros((bsz, max_w), dtype=torch.bool)
    hard_tags = torch.zeros((bsz, max_w), dtype=torch.long)
    soft_probs = torch.zeros((bsz, max_w, num_c), dtype=torch.float32)
    soft_emits = torch.zeros((bsz, max_w, num_c), dtype=torch.float32)
    is_gold = torch.zeros((bsz,), dtype=torch.bool)

    for b, w in enumerate(group):
        t_len = len(w.piece_ids)
        input_ids[b, 0] = bos_id
        input_ids[b, 1 : 1 + t_len] = torch.tensor(w.piece_ids, dtype=torch.long)
        input_ids[b, 1 + t_len] = eos_id
        attn_mask[b, : t_len + 2] = 1
        piece_feats[b, 1 : 1 + t_len] = torch.tensor(w.piece_feats, dtype=torch.float32)

        w_len = len(w.word_first)
        word_first[b, :w_len] = torch.tensor(w.word_first, dtype=torch.long)
        word_last[b, :w_len] = torch.tensor(w.word_last, dtype=torch.long)
        word_feats[b, :w_len] = torch.tensor(w.word_feats, dtype=torch.float32)
        word_mask[b, :w_len] = True
        hard_tags[b, :w_len] = torch.tensor(w.hard_tags, dtype=torch.long)
        soft_probs[b, :w_len] = torch.tensor(w.soft_probs, dtype=torch.float32)
        soft_emits[b, :w_len] = torch.tensor(w.soft_emits, dtype=torch.float32)
        is_gold[b] = w.is_gold

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "piece_feats": piece_feats,
        "word_first": word_first,
        "word_last": word_last,
        "word_feats": word_feats,
        "word_mask": word_mask,
        "hard_tags": hard_tags,
        "soft_probs": soft_probs,
        "soft_emits": soft_emits,
        "is_gold": is_gold,
    }


def make_distill_batches(
    windows: list[DistillWindow], max_tokens: int, max_batch: int, seed: int
) -> list[list[DistillWindow]]:
    rng = random.Random(seed)
    idxs = list(range(len(windows)))
    idxs.sort(key=lambda i: len(windows[i].piece_ids) + rng.uniform(-16.0, 16.0))
    batches: list[list[DistillWindow]] = []
    cur: list[DistillWindow] = []
    cur_max = 0
    for i in idxs:
        w = windows[i]
        wlen = len(w.piece_ids) + 2
        nxt_max = max(cur_max, wlen)
        if cur and (len(cur) >= max_batch or nxt_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [w]
            cur_max = wlen
        else:
            cur.append(w)
            cur_max = nxt_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def compute_distill_loss(
    student: tv2.HadithCRFTagger,
    batch_dev: dict[str, torch.Tensor],
    use_bf16: bool,
    temp: float = 2.0,
) -> torch.Tensor:
    if use_bf16:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emissions = student.forward_emissions(batch_dev).float()
    else:
        emissions = student.forward_emissions(batch_dev).float()

    assert student.crf is not None
    crf = student.crf
    mask = batch_dev["word_mask"]
    hard_tags = batch_dev["hard_tags"]
    soft_probs = batch_dev["soft_probs"]
    soft_emits = batch_dev["soft_emits"]
    is_gold = batch_dev["is_gold"]

    # 1. Exact sequence-level CRF NLL per example: (B,)
    log_z = crf._forward_alg(emissions, mask)
    gold_sc = crf._gold_score(emissions, hard_tags, mask)
    seq_nll = log_z - gold_sc  # (B,)

    if bool(is_gold.all()):
        return seq_nll.sum() / mask.float().sum().clamp(min=1.0)

    # 2. Differentiable CRF per-word marginal KL / soft-CE: (B,)
    log_margs = crf.marginals(emissions, mask)  # (B, W, C)
    kl_marg_w = (
        soft_probs * (soft_probs.clamp(min=1e-7).log() - log_margs)
    ).sum(dim=-1) * mask.float()
    kl_marg = kl_marg_w.sum(dim=-1)  # (B,)

    # 3. Temperature-scaled emission KL divergence: (B,)
    p_t = torch.softmax(soft_emits / temp, dim=-1)
    log_p_s = torch.log_softmax(emissions / temp, dim=-1)
    kl_emit_w = (
        (temp * temp) * (p_t * (p_t.clamp(min=1e-7).log() - log_p_s)).sum(dim=-1) * mask.float()
    )
    kl_emit = kl_emit_w.sum(dim=-1)  # (B,)

    unlab_loss = 0.45 * seq_nll + 0.40 * kl_marg + 0.15 * kl_emit
    per_ex = torch.where(is_gold, seq_nll, unlab_loss)
    return per_ex.sum() / mask.float().sum().clamp(min=1.0)


def run_distillation(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tv2.configure_label_mode("bio_matn")

    dev = tv2.get_device()
    use_bf16 = dev.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bos_id, eos_id, pad_id = tv2.special_token_ids(tokenizer)

    # Load gold train & locked test
    all_gold = tv2.read_v2(args.gold_train)
    test_entries = tv2.read_v2(args.test)
    for e in all_gold:
        e.labels = tv2.to_bio_matn(e.labels)
    for e in test_entries:
        e.labels = tv2.to_bio_matn(e.labels)

    gold_tr, gold_va = split_gold_train_dev(all_gold, dev_target=args.dev_size, seed=args.seed)
    va_ref = {e.hadith_id: e.labels for e in gold_va}
    te_ref = {e.hadith_id: e.labels for e in test_entries}
    print(f"Gold split: train={len(gold_tr):,} (across all 5 folds), dev_gate={len(gold_va):,}, locked_test={len(test_entries):,}", flush=True)

    # Load unlabeled pool and score with 5-fold Teacher (cached if container restarts after preemption)
    pool_entries = read_pool_gz(args.pool_gz)
    max_pieces, stride = 510, 382
    pool_windows = tv2.encode_entries(pool_entries, tokenizer, max_pieces, stride, "full")

    cache_pt = args.out / "teacher_cache_36k.pt"
    if cache_pt.exists():
        print(f"[Teacher] Loading cached 5-fold predictions from {cache_pt}...", flush=True)
        cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
        t_tags, t_probs, t_emits, t_confs = cached["tags"], cached["probs"], cached["emits"], cached["confs"]
    else:
        t_tags, t_probs, t_emits, t_confs = score_pool_with_teacher(
            args.teacher_dir, args.model, pool_entries, pool_windows, bos_id, eos_id, pad_id, dev
        )
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"tags": t_tags, "probs": t_probs, "emits": t_emits, "confs": t_confs}, cache_pt)

    c95 = sum(1 for c in t_confs.values() if c >= 0.95)
    c85 = sum(1 for c in t_confs.values() if c >= 0.85)
    c65 = sum(1 for c in t_confs.values() if c >= args.min_teacher_conf)
    print(
        f"[Teacher] Confidence tiers on {len(pool_entries):,} unlabeled hadiths: "
        f">=0.95: {c95:,} | >=0.85: {c85:,} | >={args.min_teacher_conf}: {c65:,} (kept)",
        flush=True,
    )

    # Build DistillWindows for filtered unlabeled pool
    unlab_dwin: list[DistillWindow] = []
    for w in pool_windows:
        hid = w.hadith_id
        if t_confs[hid] < args.min_teacher_conf:
            continue
        ht = [t_tags[hid][gw] for gw in w.word_indices]
        sp = [t_probs[hid][gw] for gw in w.word_indices]
        se = [t_emits[hid][gw] for gw in w.word_indices]
        unlab_dwin.append(
            DistillWindow(
                piece_ids=w.piece_ids,
                piece_feats=w.piece_feats,
                word_first=w.word_first,
                word_last=w.word_last,
                word_feats=w.word_feats,
                hard_tags=ht,
                soft_probs=sp,
                soft_emits=se,
                is_gold=False,
            )
        )

    # Build DistillWindows for Gold Train
    gold_raw_win = tv2.encode_entries(gold_tr, tokenizer, max_pieces, stride, "full")
    gold_dwin: list[DistillWindow] = []
    eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    z3 = [0.0, 0.0, 0.0]
    for w in gold_raw_win:
        gold_dwin.append(
            DistillWindow(
                piece_ids=w.piece_ids,
                piece_feats=w.piece_feats,
                word_first=w.word_first,
                word_last=w.word_last,
                word_feats=w.word_feats,
                hard_tags=w.word_labels,
                soft_probs=[eye3[t] for t in w.word_labels],
                soft_emits=[z3 for _ in w.word_labels],
                is_gold=True,
            )
        )

    all_dwin = unlab_dwin + (gold_dwin * args.gold_upsample)
    print(
        f"[Student] Training windows/epoch: {len(all_dwin):,} "
        f"({len(unlab_dwin):,} soft-teacher + {len(gold_dwin)}x{args.gold_upsample} hard-gold)",
        flush=True,
    )

    student = tv2.HadithCRFTagger(
        args.model,
        feat_dim=42,
        use_feats=True,
        use_crf=True,
        gru_hidden=256,
        dropout=0.2,
        kg_matn_dropout=0.15,
        all_db_dropout=0.05,
    )
    student.to(dev)
    if dev.type == "mps" and student.crf is not None:
        student.crf.to("cpu")

    # Initialize EMA shadow parameters on CPU/device
    ema_model = copy.deepcopy(student)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    backbone_params = [p for n, p in student.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in student.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    sample_batches = make_distill_batches(all_dwin, args.max_tokens, args.batch_size, args.seed)
    total_steps = args.epochs * len(sample_batches) + len(
        make_distill_batches(gold_dwin, args.max_tokens, args.batch_size, args.seed + 99)
    )
    warmup = max(1, int(0.08 * total_steps))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(total_steps - warmup, 1)
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.out.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.out / "best.pt"
    best_key = (-1.0, -1.0, -1.0)
    best_tag_str = ""
    best_va_metrics: dict[str, Any] = {}
    global_step = 0

    def update_ema(decay: float) -> None:
        with torch.no_grad():
            for p_s, p_e in zip(student.parameters(), ema_model.parameters(), strict=True):
                p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)

    def eval_and_maybe_save(label: str, epoch_idx: int) -> None:
        nonlocal best_key, best_tag_str, best_va_metrics
        for tag_name, cand in (("raw", student), ("ema", ema_model)):
            if global_step < 200 and tag_name == "ema":
                continue
            va_preds, _, _ = tv2.predict_entries(
                cand, gold_va, tokenizer, max_pieces, stride, "full", 24, dev
            )
            va_m = tv2.score_predictions(va_ref, va_preds)
            key = (va_m["matn_exact"], va_m["entries"], va_m["words"])
            mark = ""
            if key > best_key:
                best_key = key
                best_tag_str = f"{label}-{tag_name}"
                best_va_metrics = va_m
                torch.save(
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in cand.state_dict().items()},
                        "model_name": args.model,
                        "feat_mode": "full",
                        "use_crf": True,
                        "gru_hidden": 256,
                        "max_pieces": max_pieces,
                        "stride": stride,
                        "epoch": epoch_idx,
                        "source": best_tag_str,
                        "va_metrics": va_m,
                    },
                    best_ckpt,
                )
                mark = " *BEST*"
            print(
                f"  [{label} {tag_name:3s}] dev_matn={va_m['matn_exact']:.2f}% dev_ent={va_m['entries']:.2f}% "
                f"dev_w={va_m['words']:.2f}% ({time.time() - t_start:.0f}s){mark}",
                flush=True,
            )

    for epoch in range(args.epochs):
        student.train()
        ep_batches = make_distill_batches(all_dwin, args.max_tokens, args.batch_size, args.seed + epoch)
        running_loss = 0.0
        for b_idx, group in enumerate(ep_batches):
            optimizer.zero_grad()
            batch = collate_distill(group, bos_id, eos_id, pad_id)
            batch_dev = {kk: vv.to(dev) for kk, vv in batch.items()}
            loss = compute_distill_loss(student, batch_dev, use_bf16=use_bf16, temp=args.temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            # Ramp EMA decay from 0.98 early to 0.998 once warmed up
            ema_decay = min(0.998, (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_decay)
            running_loss += float(loss.detach())

            if (b_idx + 1) % 500 == 0:
                print(
                    f"  [ep {epoch}] step {b_idx + 1}/{len(ep_batches)} loss={running_loss / (b_idx + 1):.4f} ({time.time() - t_start:.0f}s)",
                    flush=True,
                )

        print(f"[ep {epoch}] avg_loss={running_loss / max(len(ep_batches), 1):.4f}", flush=True)
        eval_and_maybe_save(f"ep{epoch}", epoch)

    # Final low-LR Gold-only calibration epoch (checks via Dev Gate so it can only improve, never hurt!)
    student.train()
    gold_batches = make_distill_batches(gold_dwin, args.max_tokens, args.batch_size, args.seed + 99)
    g_loss = 0.0
    for group in gold_batches:
        optimizer.zero_grad()
        batch = collate_distill(group, bos_id, eos_id, pad_id)
        batch_dev = {kk: vv.to(dev) for kk, vv in batch.items()}
        loss = compute_distill_loss(student, batch_dev, use_bf16=use_bf16, temp=args.temp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1
        update_ema(0.995)
        g_loss += float(loss.detach())
    print(f"[gold-polish] avg_loss={g_loss / max(len(gold_batches), 1):.4f}", flush=True)
    eval_and_maybe_save("polish", args.epochs)

    # Reload strictly Dev-selected best checkpoint and run ONCE on Locked 300 Test!
    best_obj = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    student.load_state_dict(best_obj["state_dict"])
    student.to(dev)
    student.eval()

    te_preds, te_margs, te_emits = tv2.predict_entries(
        student, test_entries, tokenizer, max_pieces, stride, "full", 24, dev
    )
    te_m = tv2.score_predictions(te_ref, te_preds)

    # Compute confidence-coverage curve on Locked 300 Test for the single Student
    confs_te: dict[int, float] = {}
    for e in test_entries:
        hid = e.hadith_id
        path_ids = [tv2.LABEL_ID[lbl] for lbl in te_preds[hid]]
        probs_w = [[math.exp(x) for x in row] for row in te_margs[hid]]
        confs_te[hid] = min((probs_w[i][path_ids[i]] for i in range(len(path_ids))), default=1.0)

    ranked = sorted(confs_te.items(), key=lambda kv: -kv[1])
    cov_metrics = {}
    for cov in (0.70, 0.80, 0.85, 0.90, 1.00):
        k = int(round(len(ranked) * cov))
        ok = sum(
            1
            for hid, _ in ranked[:k]
            if {i for i, l in enumerate(te_preds[hid]) if l in tv2.MATN_LABELS}
            == {i for i, l in enumerate(te_ref[hid]) if l in tv2.MATN_LABELS}
        )
        cov_metrics[f"{int(cov * 100)}%"] = {"ok": ok, "n": k, "acc": round(100.0 * ok / k, 2)}

    assert student.crf is not None
    crf_params = {
        "start": student.crf.start_transitions.detach().cpu().tolist(),
        "end": student.crf.end_transitions.detach().cpu().tolist(),
        "trans": student.crf.transitions.detach().cpu().tolist(),
    }
    (args.out / "crf.json").write_text(json.dumps(crf_params), encoding="utf-8")

    with (args.out / "test-predictions.jsonl").open("w", encoding="utf-8") as f:
        for e in test_entries:
            hid = e.hadith_id
            f.write(
                json.dumps(
                    {
                        "hadith_id": hid,
                        "labels": te_preds[hid],
                        "conf": round(confs_te[hid], 5),
                        "log_margs": [[round(x, 4) for x in row] for row in te_margs[hid]],
                        "emissions": [[round(x, 4) for x in row] for row in te_emits[hid]],
                    }
                )
                + "\n"
            )

    summary = {
        "model": args.model,
        "best_source": best_tag_str,
        "unlabeled_total": len(pool_entries),
        "unlabeled_kept": c65,
        "gold_train": len(gold_tr),
        "gold_dev": len(gold_va),
        "elapsed_sec": round(time.time() - t_start, 1),
        "dev_gate": best_va_metrics,
        "test": te_m,
        "test_coverage": cov_metrics,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ DISTILLED STUDENT SUMMARY ================", flush=True)
    print(f"Best source: {best_tag_str} | Elapsed: {summary['elapsed_sec']}s", flush=True)
    print(f"DEV GATE ({len(gold_va)} entries): matn={best_va_metrics['matn_exact']:.2f}% words={best_va_metrics['words']:.2f}%", flush=True)
    print(f"LOCKED TEST (300 entries): matn={te_m['matn_exact']:.2f}% ({cov_metrics['100%']['ok']}/300) words={te_m['words']:.2f}%", flush=True)
    print(f"COVERAGE: {cov_metrics}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="CAMeL-Lab/bert-base-arabic-camelbert-ca")
    p.add_argument("--teacher-dir", type=Path, required=True)
    p.add_argument("--gold-train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--pool-gz", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev-size", type=int, default=190)
    p.add_argument("--min-teacher-conf", type=float, default=0.65)
    p.add_argument("--gold-upsample", type=int, default=3)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--head-lr", type=float, default=8e-4)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    run_distillation(args)


if __name__ == "__main__":
    main()
