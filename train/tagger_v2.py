"""Upgraded Arabic Hadith Segment Tagger (v2):
- Universal Hugging Face encoder support (BERT, RoBERTa, ModernBERT, NeoAraBERT, mGTE)
- Dual structured feature fusion from hadith-kg (narrator spans, Companion/tabaka, chain roles,
  matn_span with feature dropout, Qur'an spans, hadith type, punctuation)
- First+Last subword word pooling -> BiGRU -> Exact Linear-Chain CRF (Viterbi + marginals)
- Proper trailing-window coverage for long entries
- Differential LR (backbone vs head/CRF), cosine warmup schedule, early stopping on CV dev fold
- Multi-fold & multi-model marginal + transition ensembling with calibrated entry confidence
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

LABELS: tuple[str, ...] = ("chain", "link", "matn", "formula", "comment")
LABEL_ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
NUM_LABELS: int = len(LABELS)
MATN_LABELS: frozenset[str] = frozenset({"matn", "B-MATN", "I-MATN"})


def to_bio_matn(labels: list[str]) -> list[str]:
    out: list[str] = []
    prev_matn = False
    for lbl in labels:
        is_m = lbl in MATN_LABELS
        if is_m:
            out.append("I-MATN" if prev_matn else "B-MATN")
        else:
            out.append("O")
        prev_matn = is_m
    return out


def configure_label_mode(mode: str) -> None:
    global LABELS, LABEL_ID, NUM_LABELS
    if mode == "bio_matn":
        LABELS = ("O", "B-MATN", "I-MATN")
    else:
        LABELS = ("chain", "link", "matn", "formula", "comment")
    LABEL_ID = {label: i for i, label in enumerate(LABELS)}
    NUM_LABELS = len(LABELS)
KG_MATN_IDX_32 = (18, 19, 20, 21)
KG_MATN_IDX_42 = (18, 19, 20, 21, 32, 33, 40, 41)
SURFACE_IDX_32 = (23, 24, 25, 26)
SURFACE_IDX_42 = (23, 24, 25, 26, 35, 36, 37, 38, 39)
SURFACE_IDX_56 = (23, 24, 25, 26, 35, 36, 37, 38, 39, 49, 52, 53)


@dataclass(slots=True)
class EntryV2:
    hadith_id: int
    tokens: list[str]
    word_at: list[int]
    labels: list[str]
    word_feats: list[list[float]]
    fold: int = -1
    group_id: int | None = None


@dataclass(slots=True)
class WindowV2:
    hadith_id: int
    piece_ids: list[int]
    piece_feats: list[list[float]]
    word_indices: list[int]  # global word index in entry
    word_first: list[int]  # piece index (including +1 for BOS)
    word_last: list[int]  # piece index (including +1 for BOS)
    word_feats: list[list[float]]
    word_labels: list[int]  # 0..4, or -1 if unlabelled


def read_v2(path: Path) -> list[EntryV2]:
    out: list[EntryV2] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append(
                EntryV2(
                    hadith_id=int(d["hadith_id"]),
                    tokens=d["tokens"],
                    word_at=d["word_at"],
                    labels=d.get("labels", []),
                    word_feats=d["word_feats"],
                    fold=int(d.get("fold", -1)),
                    group_id=d.get("group_id"),
                )
            )
    return out


def special_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    bos = tokenizer.cls_token_id
    if bos is None:
        bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.sep_token_id or 0
    eos = tokenizer.sep_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        eos = bos
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = eos
    return int(bos), int(eos), int(pad)


def max_pieces_for_model(config: Any, override: int = 0) -> tuple[int, int]:
    if override > 0:
        mp = override
    else:
        max_pos = getattr(config, "max_position_embeddings", 512) or 512
        # Cap at 1022 so MPS memory stays comfortable while covering >99.8% of entries in 1 window
        mp = min(max_pos - 2, 1022)
    stride = max(128, int(mp * 0.75))
    return mp, stride


def encode_entries(
    entries: list[EntryV2],
    tokenizer: Any,
    max_pieces: int,
    stride: int,
    feat_mode: str = "full",
) -> list[WindowV2]:
    windows: list[WindowV2] = []
    feat_dim = len(entries[0].word_feats[0]) if entries and entries[0].word_feats else 32
    zero_f = [0.0] * feat_dim
    for start in range(0, len(entries), 500):
        chunk = entries[start : start + 500]
        enc = tokenizer(
            [e.tokens for e in chunk],
            is_split_into_words=True,
            add_special_tokens=False,
        )
        for i, entry in enumerate(chunk):
            piece_ids = enc["input_ids"][i]
            tok_ids = enc.word_ids(i)
            tok_to_word = {t: w for w, t in enumerate(entry.word_at)}

            # Map each piece to global word index (-1 if mark/special)
            piece_word: list[int] = []
            piece_feats: list[list[float]] = []
            for tid in tok_ids:
                w = tok_to_word.get(tid) if tid is not None else None
                if w is not None:
                    piece_word.append(w)
                    wf = _mask_feats(entry.word_feats[w], feat_mode)
                    piece_feats.append(wf)
                else:
                    piece_word.append(-1)
                    piece_feats.append(zero_f)

            n_p = len(piece_ids)
            if n_p <= max_pieces:
                starts = [0]
            else:
                starts = list(range(0, n_p - max_pieces, stride))
                last_s = n_p - max_pieces
                if not starts or starts[-1] != last_s:
                    starts.append(last_s)

            for s in starts:
                e_idx = min(s + max_pieces, n_p)
                sub_ids = piece_ids[s:e_idx]
                sub_pfeats = piece_feats[s:e_idx]
                sub_pword = piece_word[s:e_idx]

                # Group consecutive pieces belonging to each word inside this window
                w_indices: list[int] = []
                w_first: list[int] = []
                w_last: list[int] = []
                w_feats: list[list[float]] = []
                w_labels: list[int] = []
                seen_in_win: dict[int, int] = {}

                for pos, gw in enumerate(sub_pword):
                    if gw < 0:
                        continue
                    if gw not in seen_in_win:
                        seen_in_win[gw] = len(w_indices)
                        w_indices.append(gw)
                        w_first.append(pos + 1)  # +1 for BOS token
                        w_last.append(pos + 1)
                        w_feats.append(_mask_feats(entry.word_feats[gw], feat_mode))
                        w_labels.append(LABEL_ID[entry.labels[gw]] if entry.labels else -1)
                    else:
                        w_last[seen_in_win[gw]] = pos + 1

                if not w_indices:
                    continue
                windows.append(
                    WindowV2(
                        hadith_id=entry.hadith_id,
                        piece_ids=sub_ids,
                        piece_feats=sub_pfeats,
                        word_indices=w_indices,
                        word_first=w_first,
                        word_last=w_last,
                        word_feats=w_feats,
                        word_labels=w_labels,
                    )
                )
    return windows


def _mask_feats(wf: list[float], feat_mode: str) -> list[float]:
    if feat_mode == "none":
        return [0.0] * len(wf)
    if feat_mode == "no_kg_matn":
        out = list(wf)
        kg_idx = KG_MATN_IDX_42 if len(wf) >= 42 else KG_MATN_IDX_32
        for idx in kg_idx:
            if idx < len(out):
                out[idx] = 0.0
        return out
    return list(wf)


def collate_windows(
    group: list[WindowV2], bos_id: int, eos_id: int, pad_id: int
) -> dict[str, torch.Tensor]:
    max_t = max(len(w.piece_ids) for w in group) + 2
    max_w = max(len(w.word_indices) for w in group)
    bsz = len(group)
    feat_dim = len(group[0].word_feats[0]) if group and group[0].word_feats else 32

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    piece_feats = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)

    word_first = torch.zeros((bsz, max_w), dtype=torch.long)
    word_last = torch.zeros((bsz, max_w), dtype=torch.long)
    word_feats = torch.zeros((bsz, max_w, feat_dim), dtype=torch.float32)
    word_mask = torch.zeros((bsz, max_w), dtype=torch.bool)
    word_labels = torch.zeros((bsz, max_w), dtype=torch.long)

    for b, w in enumerate(group):
        t_len = len(w.piece_ids)
        input_ids[b, 0] = bos_id
        input_ids[b, 1 : 1 + t_len] = torch.tensor(w.piece_ids, dtype=torch.long)
        input_ids[b, 1 + t_len] = eos_id
        attn_mask[b, : t_len + 2] = 1
        piece_feats[b, 1 : 1 + t_len] = torch.tensor(w.piece_feats, dtype=torch.float32)

        w_len = len(w.word_indices)
        word_first[b, :w_len] = torch.tensor(w.word_first, dtype=torch.long)
        word_last[b, :w_len] = torch.tensor(w.word_last, dtype=torch.long)
        word_feats[b, :w_len] = torch.tensor(w.word_feats, dtype=torch.float32)
        word_mask[b, :w_len] = True
        if w.word_labels and w.word_labels[0] >= 0:
            word_labels[b, :w_len] = torch.tensor(w.word_labels, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "piece_feats": piece_feats,
        "word_first": word_first,
        "word_last": word_last,
        "word_feats": word_feats,
        "word_mask": word_mask,
        "word_labels": word_labels,
    }


class LinearChainCRF(nn.Module):
    """Exact linear-chain CRF in pure PyTorch with NLL loss, Viterbi decode, and exact marginals."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))

    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # emissions: (B, W, C), mask: (B, W) bool
        bsz, seq_len, _ = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (B, C)
        for i in range(1, seq_len):
            emit_i = emissions[:, i].unsqueeze(1)  # (B, 1, C)
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_i  # (B, C, C)
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            m = mask[:, i].unsqueeze(1)
            score = torch.where(m, next_score, score)
        score = score + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(score, dim=1)  # (B,)

    def _gold_score(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = emissions.shape
        b_idx = torch.arange(bsz, device=emissions.device)
        score = self.start_transitions[tags[:, 0]] + emissions[b_idx, 0, tags[:, 0]]
        for i in range(1, seq_len):
            m = mask[:, i].float()
            trans = self.transitions[tags[:, i - 1], tags[:, i]]
            emit = emissions[b_idx, i, tags[:, i]]
            score = score + (trans + emit) * m
        last_idx = mask.long().sum(dim=1) - 1
        score = score + self.end_transitions[tags[b_idx, last_idx]]
        return score

    def neg_log_likelihood(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        crf_dev = self.transitions.device
        emissions = emissions.to(crf_dev, dtype=torch.float32)
        tags = tags.to(crf_dev)
        mask = mask.to(crf_dev)
        log_z = self._forward_alg(emissions, mask)
        gold = self._gold_score(emissions, tags, mask)
        return (log_z - gold).sum() / mask.float().sum().clamp(min=1.0)

    def marginals(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Exact per-word marginal log-probabilities log P(y_t = c | x): (B, W, C)."""
        crf_dev = self.transitions.device
        emissions = emissions.to(crf_dev, dtype=torch.float32)
        mask = mask.to(crf_dev)
        bsz, seq_len, c = emissions.shape
        alphas = []
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        alphas.append(alpha)
        for i in range(1, seq_len):
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, i].unsqueeze(1),
                dim=1,
            )
            alpha = torch.where(mask[:, i].unsqueeze(1), nxt, alpha)
            alphas.append(alpha)
        log_z = torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)  # (B,)

        betas = [None] * seq_len
        beta = self.end_transitions.unsqueeze(0).expand(bsz, c).clone()
        betas[seq_len - 1] = beta
        for i in range(seq_len - 2, -1, -1):
            nxt = torch.logsumexp(
                self.transitions.unsqueeze(0)
                + emissions[:, i + 1].unsqueeze(1)
                + beta.unsqueeze(1),
                dim=2,
            )
            # If step i+1 is masked out, step i is at or past the end -> beta stays end_transitions
            beta = torch.where(mask[:, i + 1].unsqueeze(1), nxt, beta)
            betas[i] = beta

        alpha_t = torch.stack(alphas, dim=1)  # (B, W, C)
        beta_t = torch.stack(betas, dim=1)  # (B, W, C)
        log_marg = alpha_t + beta_t - log_z.view(bsz, 1, 1)
        return log_marg

    def viterbi_decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        crf_dev = self.transitions.device
        emissions = emissions.to(crf_dev, dtype=torch.float32)
        mask = mask.to(crf_dev)
        bsz, seq_len, c = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (B, C)
        history: list[torch.Tensor] = []
        for i in range(1, seq_len):
            broadcast = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C, C)
            best_score, best_prev = broadcast.max(dim=1)  # (B, C)
            next_score = best_score + emissions[:, i]
            m = mask[:, i].unsqueeze(1)
            score = torch.where(m, next_score, score)
            history.append(best_prev)

        score = score + self.end_transitions.unsqueeze(0)
        lengths = mask.long().sum(dim=1).tolist()
        best_last = score.argmax(dim=1).tolist()

        hist_cpu = [h.cpu().tolist() for h in history]
        paths: list[list[int]] = []
        for b in range(bsz):
            L = int(lengths[b])
            tag = int(best_last[b])
            seq = [tag]
            for i in range(L - 2, -1, -1):
                tag = hist_cpu[i][b][tag]
                seq.append(tag)
            seq.reverse()
            paths.append(seq)
        return paths


class HadithCRFTagger(nn.Module):
    def __init__(
        self,
        model_name: str,
        feat_dim: int = 42,
        use_feats: bool = True,
        use_crf: bool = True,
        gru_hidden: int = 256,
        dropout: float = 0.2,
        kg_matn_dropout: float = 0.15,
        all_db_dropout: float = 0.05,
        mix_layers: int = 4,
        trust_remote_code: bool = False,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.feat_dim = feat_dim
        self.use_feats = use_feats
        self.use_crf = use_crf
        self.kg_matn_dropout = kg_matn_dropout
        self.all_db_dropout = all_db_dropout
        self.mix_layers = mix_layers

        self.config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.config.output_hidden_states = True
        self.encoder = AutoModel.from_pretrained(
            model_name, config=self.config, trust_remote_code=trust_remote_code
        )
        if grad_checkpoint and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        h_dim = int(self.config.hidden_size)
        self.layer_weights = nn.Parameter(torch.zeros(mix_layers))

        if use_feats:
            self.input_feat_proj = nn.Linear(feat_dim, h_dim)
            # Zero-init so pretrained transformer starts completely unperturbed at step 0
            nn.init.zeros_(self.input_feat_proj.weight)
            nn.init.zeros_(self.input_feat_proj.bias)
            head_in = 2 * h_dim + feat_dim
        else:
            self.input_feat_proj = None
            head_in = 2 * h_dim

        self.word_proj = nn.Sequential(
            nn.Linear(head_in, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigru = nn.GRU(
            gru_hidden,
            gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * gru_hidden, NUM_LABELS)
        self.crf = LinearChainCRF(NUM_LABELS) if use_crf else None

    def _apply_feat_dropout(
        self, piece_feats: torch.Tensor, word_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or not self.use_feats:
            return piece_feats, word_feats
        bsz = piece_feats.size(0)
        fdim = piece_feats.size(-1)
        surf = SURFACE_IDX_56 if fdim >= 56 else (SURFACE_IDX_42 if fdim >= 42 else SURFACE_IDX_32)
        db_idx = [i for i in range(fdim) if i not in surf]
        kg_idx = [i for i in (KG_MATN_IDX_42 if fdim >= 42 else KG_MATN_IDX_32) if i < fdim]
        pf = piece_feats.clone()
        wf = word_feats.clone()
        for b in range(bsz):
            r = random.random()
            if r < self.all_db_dropout:
                pf[b, :, db_idx] = 0.0
                wf[b, :, db_idx] = 0.0
            elif r < self.all_db_dropout + self.kg_matn_dropout:
                pf[b, :, kg_idx] = 0.0
                wf[b, :, kg_idx] = 0.0
        return pf, wf

    def forward_emissions(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch["input_ids"]
        attn_mask = batch["attention_mask"]
        piece_feats, word_feats = self._apply_feat_dropout(
            batch["piece_feats"], batch["word_feats"]
        )

        if self.use_feats and self.input_feat_proj is not None:
            base_embeds = self.encoder.get_input_embeddings()(input_ids)
            inputs_embeds = base_embeds + self.input_feat_proj(piece_feats)
            enc_out = self.encoder(
                inputs_embeds=inputs_embeds, attention_mask=attn_mask, output_hidden_states=True
            )
        else:
            enc_out = self.encoder(
                input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True
            )

        if enc_out.hidden_states is not None and len(enc_out.hidden_states) >= self.mix_layers:
            stacked = torch.stack(enc_out.hidden_states[-self.mix_layers :], dim=0)  # (K, B, T, H)
            w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            hidden = (stacked * w).sum(dim=0)
        else:
            hidden = enc_out.last_hidden_state  # (B, T, H)
        bsz, w_len = batch["word_first"].shape
        h_dim = hidden.size(-1)
        idx_f = batch["word_first"].unsqueeze(-1).expand(bsz, w_len, h_dim)
        idx_l = batch["word_last"].unsqueeze(-1).expand(bsz, w_len, h_dim)
        h_first = hidden.gather(1, idx_f)
        h_last = hidden.gather(1, idx_l)

        if self.use_feats:
            word_in = torch.cat([h_first, h_last, word_feats], dim=-1)
        else:
            word_in = torch.cat([h_first, h_last], dim=-1)

        proj = self.word_proj(word_in)
        gru_out, _ = self.bigru(proj)
        emissions = self.classifier(self.head_drop(gru_out))
        return emissions

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        emissions = self.forward_emissions(batch)
        mask = batch["word_mask"]
        labels = batch["word_labels"]
        if self.crf is not None:
            return self.crf.neg_log_likelihood(emissions, labels, mask)
        flat_e = emissions.reshape(-1, NUM_LABELS)
        flat_y = torch.where(mask.reshape(-1), labels.reshape(-1), torch.full_like(labels.reshape(-1), -100))
        return nn.functional.cross_entropy(flat_e, flat_y, ignore_index=-100)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def score_predictions(
    reference: dict[int, list[str]], predicted: dict[int, list[str]]
) -> dict[str, Any]:
    total_w = right_w = exact_e = exact_m = tp_m = fp_m = fn_m = 0
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for hid, ref in reference.items():
        pred = predicted[hid]
        total_w += len(ref)
        right_w += sum(a == b for a, b in zip(ref, pred, strict=True))
        exact_e += int(ref == pred)
        rm = {i for i, l in enumerate(ref) if l in MATN_LABELS}
        pm = {i for i, l in enumerate(pred) if l in MATN_LABELS}
        tp_m += len(rm & pm)
        fp_m += len(pm - rm)
        fn_m += len(rm - pm)
        exact_m += int(rm == pm)
        for a, b in zip(ref, pred, strict=True):
            if a == b:
                tp[a] += 1
            else:
                fp[b] += 1
                fn[a] += 1
    n = max(len(reference), 1)
    f1 = {}
    for lab in LABELS:
        d = 2 * tp[lab] + fp[lab] + fn[lab]
        f1[lab] = round(100.0 * 2 * tp[lab] / d, 2) if d > 0 else None
    return {
        "n": len(reference),
        "words": round(100.0 * right_w / max(total_w, 1), 2),
        "entries": round(100.0 * exact_e / n, 2),
        "matn_p": round(100.0 * tp_m / max(tp_m + fp_m, 1), 2),
        "matn_r": round(100.0 * tp_m / max(tp_m + fn_m, 1), 2),
        "matn_exact": round(100.0 * exact_m / n, 2),
        "f1": f1,
    }


def make_dynamic_batches(
    windows: list[WindowV2],
    max_tokens: int,
    max_batch: int,
    shuffle: bool,
    seed: int,
) -> list[list[WindowV2]]:
    """Length-bucketed dynamic token-budget batching (cuts padding ~2-3x on MPS)."""
    rng = random.Random(seed)
    idxs = list(range(len(windows)))
    if shuffle:
        # Sort by length + mild jitter so similar lengths share batches while varying each epoch
        idxs.sort(key=lambda i: len(windows[i].piece_ids) + rng.uniform(-16.0, 16.0))
    else:
        idxs.sort(key=lambda i: len(windows[i].piece_ids))

    batches: list[list[WindowV2]] = []
    cur: list[WindowV2] = []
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
    if shuffle:
        rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict_entries(
    model: HadithCRFTagger,
    entries: list[EntryV2],
    tokenizer: Any,
    max_pieces: int,
    stride: int,
    feat_mode: str,
    batch_size: int,
    dev: torch.device,
) -> tuple[dict[int, list[str]], dict[int, list[list[float]]], dict[int, list[list[float]]]]:
    """Return (predicted_labels, per_word_log_marginals, per_word_emissions) keyed by hadith_id."""
    model.eval()
    bos_id, eos_id, pad_id = special_token_ids(tokenizer)
    windows = encode_entries(entries, tokenizer, max_pieces, stride, feat_mode)
    eval_batches = make_dynamic_batches(windows, max_tokens=2048, max_batch=max(batch_size, 12), shuffle=False, seed=0)

    best_pred: dict[tuple[int, int], tuple[int, int]] = {}
    best_marg: dict[tuple[int, int], tuple[int, list[float]]] = {}
    best_emit: dict[tuple[int, int], tuple[int, list[float]]] = {}

    for group in eval_batches:
        batch = collate_windows(group, bos_id, eos_id, pad_id)
        batch_dev = {kk: vv.to(dev) for kk, vv in batch.items()}
        emissions = model.forward_emissions(batch_dev)  # (B, W, C)
        mask = batch_dev["word_mask"]
        if model.crf is not None:
            paths = model.crf.viterbi_decode(emissions, mask)
            log_margs = model.crf.marginals(emissions, mask).cpu().tolist()
        else:
            paths = emissions.argmax(-1).cpu().tolist()
            log_margs = torch.log_softmax(emissions.float(), dim=-1).cpu().tolist()
        emits_cpu = emissions.float().cpu().tolist()

        for b, w in enumerate(group):
            w_len = len(w.word_indices)
            for pos in range(w_len):
                gw = w.word_indices[pos]
                edge = min(pos, w_len - 1 - pos)
                key = (w.hadith_id, gw)
                if key not in best_pred or edge > best_pred[key][0]:
                    best_pred[key] = (edge, int(paths[b][pos]))
                    best_marg[key] = (edge, log_margs[b][pos])
                    best_emit[key] = (edge, emits_cpu[b][pos])

    preds: dict[int, list[str]] = {}
    margs: dict[int, list[list[float]]] = {}
    emits: dict[int, list[list[float]]] = {}
    for e in entries:
        n_w = len(e.word_at)
        preds[e.hadith_id] = [LABELS[best_pred[(e.hadith_id, i)][1]] for i in range(n_w)]
        margs[e.hadith_id] = [best_marg[(e.hadith_id, i)][1] for i in range(n_w)]
        emits[e.hadith_id] = [best_emit[(e.hadith_id, i)][1] for i in range(n_w)]
    return preds, margs, emits


def train_fold(
    args: argparse.Namespace,
    fold: int,
    all_train: list[EntryV2],
    test_entries: list[EntryV2],
    fold_out: Path,
) -> dict[str, Any]:
    seed = args.seed + fold * 101
    random.seed(seed)
    torch.manual_seed(seed)

    tr_entries = [e for e in all_train if e.fold != fold]
    va_entries = [e for e in all_train if e.fold == fold]
    va_ref = {e.hadith_id: e.labels for e in va_entries}
    te_ref = {e.hadith_id: e.labels for e in test_entries}

    feat_dim = len(tr_entries[0].word_feats[0])
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = HadithCRFTagger(
        args.model,
        feat_dim=feat_dim,
        use_feats=(args.feat_mode != "none"),
        use_crf=(not args.no_crf),
        gru_hidden=args.gru_hidden,
        dropout=args.dropout,
        kg_matn_dropout=args.kg_matn_dropout,
        all_db_dropout=args.all_db_dropout,
        trust_remote_code=args.trust_remote_code,
        grad_checkpoint=args.grad_checkpoint,
    )
    max_pieces, stride = max_pieces_for_model(model.config, args.max_pieces)
    bos_id, eos_id, pad_id = special_token_ids(tokenizer)
    dev = get_device()
    model.to(dev)
    if dev.type == "mps" and model.crf is not None:
        # Keep sequential CRF loop on CPU (~10x faster than MPS kernel launch overhead)
        model.crf.to("cpu")

    tr_windows = encode_entries(tr_entries, tokenizer, max_pieces, stride, args.feat_mode)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    sample_batches = make_dynamic_batches(tr_windows, args.max_tokens, args.batch_size, True, seed)
    steps_per_epoch = math.ceil(len(sample_batches) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.10 * total_steps))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(total_steps - warmup, 1)
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"[fold {fold}] {args.model} | feat={args.feat_mode} crf={not args.no_crf} "
        f"| tr={len(tr_entries)} ({len(tr_windows)} win, ~{len(sample_batches)} b/ep) va={len(va_entries)} "
        f"| max_pieces={max_pieces} dev={dev}",
        flush=True,
    )

    fold_out.mkdir(parents=True, exist_ok=True)
    best_key = (-1.0, -1.0, -1.0)
    best_epoch = -1
    best_va_metrics: dict[str, Any] = {}
    patience_left = args.patience
    best_ckpt = fold_out / "best.pt"

    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        ep_batches = make_dynamic_batches(tr_windows, args.max_tokens, args.batch_size, True, seed + epoch)
        optimizer.zero_grad()
        running_loss = 0.0
        n_batches = 0

        for step_idx, group in enumerate(ep_batches):
            batch = collate_windows(group, bos_id, eos_id, pad_id)
            batch_dev = {kk: vv.to(dev) for kk, vv in batch.items()}
            loss = model.loss(batch_dev) / args.grad_accum
            loss.backward()
            running_loss += float(loss.detach()) * args.grad_accum
            n_batches += 1

            is_last = step_idx + 1 == len(ep_batches)
            if (step_idx + 1) % args.grad_accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if dev.type == "mps" and (step_idx + 1) % 60 == 0:
                torch.mps.empty_cache()

        va_preds, _, _ = predict_entries(
            model, va_entries, tokenizer, max_pieces, stride, args.feat_mode, args.eval_batch_size, dev
        )
        va_m = score_predictions(va_ref, va_preds)
        key = (va_m["matn_exact"], va_m["entries"], va_m["words"])
        elapsed = time.time() - started
        improved = ""
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_va_metrics = va_m
            patience_left = args.patience
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_name": args.model,
                    "feat_mode": args.feat_mode,
                    "use_crf": not args.no_crf,
                    "gru_hidden": args.gru_hidden,
                    "max_pieces": max_pieces,
                    "stride": stride,
                    "epoch": epoch,
                    "va_metrics": va_m,
                },
                best_ckpt,
            )
            improved = " *BEST*"
        else:
            patience_left -= 1

        print(
            f"[fold {fold}] ep {epoch:02d} loss={running_loss / max(n_batches, 1):.4f} "
            f"va_matn={va_m['matn_exact']:.2f} va_ent={va_m['entries']:.2f} va_w={va_m['words']:.2f} "
            f"({elapsed:.0f}s){improved}",
            flush=True,
        )
        if epoch >= args.min_epochs - 1 and patience_left <= 0:
            print(f"[fold {fold}] early stop at epoch {epoch} (best={best_epoch})", flush=True)
            break

    # Reload best checkpoint and produce OOF + test predictions, marginals, emissions, transitions
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    if dev.type == "mps" and model.crf is not None:
        model.crf.to("cpu")

    va_preds, va_margs, va_emits = predict_entries(
        model, va_entries, tokenizer, max_pieces, stride, args.feat_mode, args.eval_batch_size, dev
    )
    te_preds, te_margs, te_emits = predict_entries(
        model, test_entries, tokenizer, max_pieces, stride, args.feat_mode, args.eval_batch_size, dev
    )
    te_m = score_predictions(te_ref, te_preds)

    crf_params = None
    if model.crf is not None:
        crf_params = {
            "start": model.crf.start_transitions.detach().cpu().tolist(),
            "end": model.crf.end_transitions.detach().cpu().tolist(),
            "trans": model.crf.transitions.detach().cpu().tolist(),
        }

    with (fold_out / "oof-predictions.jsonl").open("w", encoding="utf-8") as f:
        for e in va_entries:
            hid = e.hadith_id
            f.write(
                json.dumps(
                    {
                        "hadith_id": hid,
                        "labels": va_preds[hid],
                        "log_margs": [[round(x, 4) for x in row] for row in va_margs[hid]],
                        "emissions": [[round(x, 4) for x in row] for row in va_emits[hid]],
                    }
                )
                + "\n"
            )
    with (fold_out / "test-predictions.jsonl").open("w", encoding="utf-8") as f:
        for e in test_entries:
            hid = e.hadith_id
            f.write(
                json.dumps(
                    {
                        "hadith_id": hid,
                        "labels": te_preds[hid],
                        "log_margs": [[round(x, 4) for x in row] for row in te_margs[hid]],
                        "emissions": [[round(x, 4) for x in row] for row in te_emits[hid]],
                    }
                )
                + "\n"
            )
    if crf_params is not None:
        (fold_out / "crf.json").write_text(json.dumps(crf_params), encoding="utf-8")

    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "val": best_va_metrics,
        "test": te_m,
    }
    (fold_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[fold {fold}] DONE best_ep={best_epoch} | "
        f"val matn={best_va_metrics['matn_exact']:.2f} ent={best_va_metrics['entries']:.2f} | "
        f"test matn={te_m['matn_exact']:.2f} ent={te_m['entries']:.2f} w={te_m['words']:.2f}",
        flush=True,
    )
    if dev.type == "mps":
        torch.mps.empty_cache()
    return summary


def ensemble_decode(
    pred_files: list[Path],
    crf_files: list[Path],
    weights: list[float] | None = None,
) -> tuple[dict[int, list[str]], dict[int, float]]:
    """Average CRF emissions + transitions (or log-marginals) across folds/models and Viterbi decode.
    Returns (predicted_labels, entry_confidence_score)."""
    if weights is None:
        weights = [1.0] * len(pred_files)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    emits_acc: dict[int, torch.Tensor] = {}
    margs_acc: dict[int, torch.Tensor] = {}
    for pf, wt in zip(pred_files, weights, strict=True):
        with pf.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                hid = int(d["hadith_id"])
                em = torch.tensor(d["emissions"], dtype=torch.float32) * wt
                mg = torch.tensor(d["log_margs"], dtype=torch.float32) * wt
                if hid not in emits_acc:
                    emits_acc[hid] = em
                    margs_acc[hid] = mg
                else:
                    emits_acc[hid] += em
                    margs_acc[hid] += mg

    # Average CRF transitions if available
    crf = None
    if crf_files and all(p.exists() for p in crf_files):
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
    confs: dict[int, float] = {}
    for hid in sorted(emits_acc):
        em = emits_acc[hid].unsqueeze(0)  # (1, W, C)
        mask = torch.ones((1, em.size(1)), dtype=torch.bool)
        if crf is not None:
            path = crf.viterbi_decode(em, mask)[0]
            log_m = crf.marginals(em, mask)[0]  # (W, C)
        else:
            log_m = torch.log_softmax(margs_acc[hid], dim=-1)
            path = log_m.argmax(-1).tolist()
        probs = log_m.detach().exp()
        chosen_p = [float(probs[i, path[i]].item()) for i in range(len(path))]
        # Entry confidence: minimum marginal probability across all words
        confs[hid] = min(chosen_p) if chosen_p else 1.0
        preds[hid] = [LABELS[t] for t in path]
    return preds, confs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train", type=Path, default=Path("data/tagger/v2/train.jsonl"))
    p.add_argument("--test", type=Path, default=Path("data/tagger/v2/test.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--feat-mode", choices=["full", "no_kg_matn", "none"], default="full")
    p.add_argument("--no-crf", action="store_true")
    p.add_argument("--gru-hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--kg-matn-dropout", type=float, default=0.15)
    p.add_argument("--all-db-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=1600)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--head-lr", type=float, default=8e-4)
    p.add_argument("--max-pieces", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--label-mode", choices=["5class", "bio_matn"], default="5class")
    args = p.parse_args()

    configure_label_mode(args.label_mode)
    all_train = read_v2(args.train)
    test_entries = read_v2(args.test)
    if args.label_mode == "bio_matn":
        for e in all_train:
            e.labels = to_bio_matn(e.labels)
        for e in test_entries:
            e.labels = to_bio_matn(e.labels)
    te_ref = {e.hadith_id: e.labels for e in test_entries}
    tr_ref = {e.hadith_id: e.labels for e in all_train}

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for f in args.folds:
        fold_dir = args.out / f"fold-{f}"
        summaries.append(train_fold(args, f, all_train, test_entries, fold_dir))

    # Aggregate OOF across completed folds + ensemble test predictions
    oof_preds: dict[int, list[str]] = {}
    test_files: list[Path] = []
    crf_files: list[Path] = []
    for f in args.folds:
        fdir = args.out / f"fold-{f}"
        for line in (fdir / "oof-predictions.jsonl").open(encoding="utf-8"):
            d = json.loads(line)
            oof_preds[int(d["hadith_id"])] = d["labels"]
        test_files.append(fdir / "test-predictions.jsonl")
        if (fdir / "crf.json").exists():
            crf_files.append(fdir / "crf.json")

    oof_ref = {hid: tr_ref[hid] for hid in oof_preds}
    oof_metrics = score_predictions(oof_ref, oof_preds)

    ens_preds, ens_confs = ensemble_decode(test_files, crf_files)
    ens_metrics = score_predictions(te_ref, ens_preds)

    with (args.out / "ens-test-predictions.jsonl").open("w", encoding="utf-8") as f:
        for hid in sorted(ens_preds):
            f.write(
                json.dumps(
                    {
                        "hadith_id": hid,
                        "labels": ens_preds[hid],
                        "conf": round(ens_confs[hid], 5),
                    }
                )
                + "\n"
            )

    final_report = {
        "model": args.model,
        "feat_mode": args.feat_mode,
        "use_crf": not args.no_crf,
        "folds": args.folds,
        "oof": oof_metrics,
        "ensemble_test": ens_metrics,
        "per_fold": summaries,
    }
    (args.out / "report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\n================ RUN SUMMARY ================", flush=True)
    print(f"Model: {args.model} (feat={args.feat_mode}, crf={not args.no_crf})", flush=True)
    print(f"OOF  ({oof_metrics['n']} entries): matn={oof_metrics['matn_exact']:.2f}% ent={oof_metrics['entries']:.2f}% words={oof_metrics['words']:.2f}% f1={oof_metrics['f1']}", flush=True)
    print(f"TEST ({ens_metrics['n']} entries): matn={ens_metrics['matn_exact']:.2f}% ent={ens_metrics['entries']:.2f}% words={ens_metrics['words']:.2f}% f1={ens_metrics['f1']}", flush=True)


if __name__ == "__main__":
    main()
