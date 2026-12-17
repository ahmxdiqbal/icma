"""Memory-efficient MLX LoRA trainer for Qwen3.5 / Qwen3 boundary segmentation on 16GB Macs.

Key breakthrough over stock `mlx_lm.lora`:
Stock `mlx_lm` computes the 248,320-vocab lm_head over ALL prompt+completion tokens (~2.5-5 GB
forward+backward!), causing Metal OOM on 16GB Apple Silicon Macs even at seq_len=1280.
This script runs the backbone once, slices ONLY the ~15-30 completion hidden states BEFORE
applying the 248k-vocab projection (cutting logit memory by >100x!), and gradient-checkpoints
every transformer/DeltaNet layer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers


def load_pairs(path: Path, tokenizer, max_seq_length: int) -> list[tuple[list[int], int]]:
    items: list[tuple[list[int], int]] = []
    skipped = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            msgs = [
                {"role": "user", "content": d["prompt"]},
                {"role": "assistant", "content": d["completion"]},
            ]
            full = tokenizer.apply_chat_template(
                msgs, return_dict=False, enable_thinking=False
            )
            pref = tokenizer.apply_chat_template(
                msgs[:-1], add_generation_prompt=True, return_dict=False, enable_thinking=False
            )
            if len(full) > max_seq_length:
                skipped += 1
                continue
            items.append((full, len(pref)))
    print(f"Loaded {len(items)} items from {path.name} (skipped {skipped} > {max_seq_length} toks)", flush=True)
    return items


def apply_grad_checkpoint(model) -> None:
    """Apply MLX gradient checkpointing to every layer class."""
    seen_types = set()
    for layer in model.layers:
        t = type(layer)
        if t not in seen_types:
            grad_checkpoint(layer)
            seen_types.add(t)


def completion_loss(model, tokens_arr: mx.array, offset: int) -> tuple[mx.array, int]:
    """Compute exact cross-entropy loss ONLY on completion tokens (offset .. L-1)."""
    lm = model.language_model if hasattr(model, "language_model") else model
    inp = tokens_arr[:, :-1]  # (1, L-1)
    hidden = lm.model(inp)  # (1, L-1, H)
    start = max(0, offset - 1)
    h_comp = hidden[:, start:, :]  # (1, C, H) — typically C ~ 15..35 tokens!
    t_comp = tokens_arr[:, start + 1 :]  # (1, C)
    if getattr(lm.args, "tie_word_embeddings", False):
        logits = lm.model.embed_tokens.as_linear(h_comp)
    else:
        logits = lm.lm_head(h_comp)
    loss = nn.losses.cross_entropy(logits.astype(mx.float32), t_comp, reduction="mean")
    return loss, int(t_comp.shape[1])


def save_adapters(model, adapter_dir: Path, config: dict) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), weights)
    (adapter_dir / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--num-layers", type=int, default=24)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--scale", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-length", type=int, default=2560)
    p.add_argument("--max-steps", type=int, default=0, help="if >0, stop after this many train items (smoke test)")
    p.add_argument("--report-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261213)
    args = p.parse_args()

    random.seed(args.seed)
    mx.random.seed(args.seed)

    print(f"Loading {args.model}...", flush=True)
    model, tokenizer = load(args.model)
    model.freeze()

    lora_cfg = {
        "rank": args.rank,
        "dropout": args.dropout,
        "scale": args.scale,
    }
    linear_to_lora_layers(model, args.num_layers, lora_cfg)
    apply_grad_checkpoint(model)

    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"LoRA layers={args.num_layers} rank={args.rank} trainable={n_trainable/1e6:.2f}M", flush=True)

    train_items = load_pairs(args.train, tokenizer, args.max_seq_length)
    valid_items = load_pairs(args.valid, tokenizer, args.max_seq_length)

    total_items = args.epochs * len(train_items)
    if args.max_steps > 0:
        total_items = min(total_items, args.max_steps)
    total_updates = max(1, math.ceil(total_items / args.grad_accum))
    warmup_updates = max(1, int(0.08 * total_updates))

    def lr_at(upd: int) -> float:
        if upd < warmup_updates:
            return args.lr * (upd + 1) / warmup_updates
        prog = (upd - warmup_updates) / max(total_updates - warmup_updates, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    adapter_cfg = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": lora_cfg,
    }

    def loss_fn(m, toks_arr, off):
        l, _ = completion_loss(m, toks_arr, off)
        return l

    val_and_grad = nn.value_and_grad(model, loss_fn)

    def eval_valid(max_n: int = 80) -> float:
        model.eval()
        sub = valid_items[:max_n]
        tot = 0.0
        for toks, off in sub:
            arr = mx.array([toks], dtype=mx.int32)
            l, _ = completion_loss(model, arr, off)
            mx.eval(l)
            tot += float(l.item())
        model.train()
        return tot / max(len(sub), 1)

    best_val = 999.0
    v0 = eval_valid(25)
    print(f"Initial valid loss (25 items): {v0:.4f}", flush=True)

    seen = 0
    updates = 0
    grad_acc = None
    acc_count = 0
    running_loss = 0.0
    report_n = 0
    started = time.time()

    model.train()
    for ep in range(args.epochs):
        order = list(range(len(train_items)))
        random.Random(args.seed + ep).shuffle(order)
        for idx in order:
            toks, off = train_items[idx]
            arr = mx.array([toks], dtype=mx.int32)
            lval, grads = val_and_grad(model, arr, off)
            mx.eval(lval, grads)

            if grad_acc is None:
                grad_acc = grads
            else:
                grad_acc = tree_map(lambda a, b: a + b, grad_acc, grads)
                mx.eval(grad_acc)
            acc_count += 1
            running_loss += float(lval.item())
            report_n += 1
            seen += 1

            is_end = (seen == total_items) or (idx == order[-1])
            if acc_count >= args.grad_accum or is_end:
                avg_grads = tree_map(lambda g: g / acc_count, grad_acc)
                sq_sum = mx.array(0.0)
                for _, v in tree_flatten(avg_grads):
                    sq_sum = sq_sum + (v * v).sum()
                gnorm = math.sqrt(float(sq_sum.item()))
                if gnorm > 1.0:
                    scale = 1.0 / gnorm
                    avg_grads = tree_map(lambda g: g * scale, avg_grads)
                optimizer.learning_rate = lr_at(updates)
                optimizer.update(model, avg_grads)
                mx.eval(model.state, optimizer.state)
                grad_acc = None
                acc_count = 0
                updates += 1

            if seen % 25 == 0:
                mx.clear_cache()

            if seen % args.report_every == 0 or seen == total_items:
                dt = time.time() - started
                peak_gb = mx.get_peak_memory() / 1e9
                print(
                    f"ep {ep} item {seen}/{total_items} upd {updates} "
                    f"loss={running_loss / max(report_n, 1):.4f} "
                    f"lr={lr_at(max(updates - 1, 0)):.2e} "
                    f"peak={peak_gb:.2f}GB ({dt:.0f}s, {dt/seen:.2f}s/it)",
                    flush=True,
                )
                running_loss = 0.0
                report_n = 0

            if args.save_every > 0 and seen % args.save_every == 0 and seen < total_items:
                save_adapters(model, args.out / f"step-{seen}", adapter_cfg)
                vl = eval_valid(60)
                mark = ""
                if vl < best_val:
                    best_val = vl
                    save_adapters(model, args.out / "best", adapter_cfg)
                    mark = " *BEST*"
                print(f"--- step {seen}: val60={vl:.4f}{mark} ---", flush=True)

            if seen >= total_items:
                break

        # End-of-epoch validation + checkpoint save
        ep_dir = args.out / f"epoch-{ep}"
        save_adapters(model, ep_dir, adapter_cfg)
        vl = eval_valid(len(valid_items))
        dt = time.time() - started
        mark = ""
        if vl < best_val:
            best_val = vl
            save_adapters(model, args.out / "best", adapter_cfg)
            mark = " *BEST*"
        print(f"=== END EPOCH {ep}: valid_loss={vl:.4f} peak={mx.get_peak_memory()/1e9:.2f}GB ({dt:.0f}s){mark} ===", flush=True)
        if seen >= total_items:
            break


if __name__ == "__main__":
    main()
