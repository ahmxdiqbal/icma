"""Run v7 (56 features + chain footer, 2,389 train + 300 locked test) folds on Modal NVIDIA L4 GPUs.

Isolated Checkpoint 1 (Step 1 alone: v7 features + unchanged bio_matn trainer on Fold 0):
  ./train/.venv/bin/modal run train/modal_train_v7.py --preset custom \
    --model CAMeL-Lab/bert-base-arabic-camelbert-ca \
    --run-name camelbert-ca-v7-step1-f0 --folds 0 --label-mode bio_matn
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-tagger-v7")

hf_vol = modal.Volume.from_name("icma-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("icma-runs", create_if_missing=True)

# Reuse exact same pip layer so Modal hits its cached image immediately
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "accelerate>=1.0.0",
        "sentencepiece",
    )
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(ROOT / "train" / "tagger_v2.py", "/app/tagger_v2.py")
    .add_local_file(ROOT / "data" / "tagger" / "v7" / "train.jsonl", "/data/train.jsonl")
    .add_local_file(ROOT / "data" / "tagger" / "v7" / "test.jsonl", "/data/test.jsonl")
)


@APP.function(
    image=IMAGE,
    gpu="L4",
    timeout=3600,
    volumes={"/hf-cache": hf_vol, "/runs": runs_vol},
)
def train_single_fold(
    model: str,
    run_name: str,
    fold: int,
    epochs: int = 12,
    min_epochs: int = 4,
    patience: int = 3,
    lr: float = 4e-5,
    head_lr: float = 8e-4,
    max_pieces: int = 0,
    max_tokens: int = 1600,
    grad_checkpoint: bool = False,
    label_mode: str = "bio_matn",
    extra_args: list[str] | None = None,
) -> dict:
    tmp_out = Path(f"/tmp/run_fold_{fold}")
    tmp_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "/app/tagger_v2.py",
        "--model", model,
        "--train", "/data/train.jsonl",
        "--test", "/data/test.jsonl",
        "--out", str(tmp_out),
        "--folds", str(fold),
        "--epochs", str(epochs),
        "--min-epochs", str(min_epochs),
        "--patience", str(patience),
        "--lr", str(lr),
        "--head-lr", str(head_lr),
        "--max-pieces", str(max_pieces),
        "--max-tokens", str(max_tokens),
        "--label-mode", str(label_mode),
    ]
    if grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if extra_args:
        cmd.extend(extra_args)

    print(f"[modal v7 {run_name} fold {fold}] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    vol_fold_dir = Path(f"/runs/v7/{run_name}/fold-{fold}")
    vol_fold_dir.mkdir(parents=True, exist_ok=True)
    for src in (tmp_out / f"fold-{fold}").iterdir():
        shutil.copy2(src, vol_fold_dir / src.name)
    hf_vol.commit()
    runs_vol.commit()

    summary = json.loads((vol_fold_dir / "summary.json").read_text(encoding="utf-8"))
    summary["run_name"] = run_name
    return summary


@APP.local_entrypoint()
def main(
    preset: str = "custom",
    model: str = "CAMeL-Lab/bert-base-arabic-camelbert-ca",
    run_name: str = "camelbert-ca-v7-step1-f0",
    folds: str = "0",
    label_mode: str = "bio_matn",
    lr: float = 4e-5,
    head_lr: float = 8e-4,
    max_tokens: int = 1600,
    grad_checkpoint: bool = False,
    extra_args: str = "",
) -> None:
    fold_list = [int(x.strip()) for x in folds.split(",") if x.strip()]
    parsed_extra = [x for x in extra_args.split() if x] if extra_args else []
    specs = [
        {
            "model": model,
            "run_name": run_name,
            "label_mode": label_mode,
            "lr": lr,
            "head_lr": head_lr,
            "max_tokens": max_tokens,
            "grad_checkpoint": grad_checkpoint,
            "extra_args": parsed_extra,
        }
    ]

    handles = []
    for sp in specs:
        print(f"Spawning {len(fold_list)} fold(s): {sp['model']} ({sp['label_mode']}) -> {sp['run_name']}", flush=True)
        for f in fold_list:
            h = train_single_fold.spawn(
                model=sp["model"],
                run_name=sp["run_name"],
                fold=f,
                lr=sp["lr"],
                head_lr=sp["head_lr"],
                max_tokens=sp["max_tokens"],
                grad_checkpoint=sp["grad_checkpoint"],
                label_mode=sp["label_mode"],
                extra_args=sp["extra_args"],
            )
            handles.append((sp["run_name"], f, h))

    print(f"Total spawned GPU jobs: {len(handles)}. Waiting & downloading as they finish...", flush=True)
    summaries = []
    for rname, f, h in handles:
        s = h.get()
        summaries.append(s)
        print(
            f"  DONE {rname} fold-{f} (best ep {s['best_epoch']}): "
            f"val_matn={s['val']['matn_exact']:.2f}% test_matn={s['test']['matn_exact']:.2f}%",
            flush=True,
        )
        fold_local = ROOT / "data" / "tagger" / "v7" / "runs" / rname / f"fold-{f}"
        fold_local.mkdir(parents=True, exist_ok=True)
        for fname in ("best.pt", "crf.json", "oof-predictions.jsonl", "test-predictions.jsonl", "summary.json"):
            remote_p = f"v7/{rname}/fold-{f}/{fname}"
            with (fold_local / fname).open("wb") as fp:
                for chunk in runs_vol.read_file(remote_p):
                    fp.write(chunk)
        print(f"  Downloaded {rname}/fold-{f} -> {fold_local}", flush=True)

    print("\n=== ALL V7 MODAL JOBS COMPLETE ===", flush=True)
    for s in summaries:
        print(f"  {s['run_name']:28s} fold-{s['fold']}: val={s['val']['matn_exact']:.2f}% test={s['test']['matn_exact']:.2f}%", flush=True)
