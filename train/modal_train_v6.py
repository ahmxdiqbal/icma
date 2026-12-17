"""Run v6_r2 (2,389 train + 300 locked test) folds in parallel on Modal NVIDIA L4 GPUs.

Supports launching single runs OR the full 3-architecture 15-model bio_matn Teacher in one shot:
  ./train/.venv/bin/modal run --detach train/modal_train_v6.py --preset teacher3_bio
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-tagger-v6")

hf_vol = modal.Volume.from_name("icma-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("icma-runs", create_if_missing=True)

# Reuse exact same pip layer as modal_train.py so Modal hits its cached image in ~2s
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
    .add_local_file(ROOT / "data" / "tagger" / "v6_r2" / "train.jsonl", "/data/train.jsonl")
    .add_local_file(ROOT / "data" / "tagger" / "v6_r2" / "test.jsonl", "/data/test.jsonl")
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

    print(f"[modal v6 {run_name} fold {fold}] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    vol_fold_dir = Path(f"/runs/v6/{run_name}/fold-{fold}")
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
    preset: str = "teacher3_bio",
    model: str = "",
    run_name: str = "",
    folds: str = "0,1,2,3,4",
    label_mode: str = "bio_matn",
    lr: float = 4e-5,
    head_lr: float = 8e-4,
    max_tokens: int = 1600,
    grad_checkpoint: bool = False,
) -> None:
    fold_list = [int(x.strip()) for x in folds.split(",") if x.strip()]
    specs: list[dict] = []
    if preset == "teacher3_bio":
        specs = [
            {
                "model": "CAMeL-Lab/bert-base-arabic-camelbert-ca",
                "run_name": "camelbert-ca-v6-biomatn",
                "label_mode": "bio_matn",
                "lr": 4e-5,
                "head_lr": 8e-4,
                "max_tokens": 1600,
                "grad_checkpoint": False,
            },
            {
                "model": "NAMAA-Space/AraModernBert-Base-V1.0",
                "run_name": "aramodernbert-v6-biomatn",
                "label_mode": "bio_matn",
                "lr": 4e-5,
                "head_lr": 8e-4,
                "max_tokens": 1600,
                "grad_checkpoint": False,
            },
            {
                "model": "aubmindlab/bert-large-arabertv02",
                "run_name": "arabert-large-v6-biomatn",
                "label_mode": "bio_matn",
                "lr": 2.5e-5,
                "head_lr": 6e-4,
                "max_tokens": 1400,
                "grad_checkpoint": True,
            },
        ]
    elif preset == "teacher2_5class":
        specs = [
            {
                "model": "CAMeL-Lab/bert-base-arabic-camelbert-ca",
                "run_name": "camelbert-ca-v6-5class",
                "label_mode": "5class",
                "lr": 4e-5,
                "head_lr": 8e-4,
                "max_tokens": 1600,
                "grad_checkpoint": False,
            },
            {
                "model": "NAMAA-Space/AraModernBert-Base-V1.0",
                "run_name": "aramodernbert-v6-5class",
                "label_mode": "5class",
                "lr": 4e-5,
                "head_lr": 8e-4,
                "max_tokens": 1600,
                "grad_checkpoint": False,
            },
        ]
    else:
        assert model and run_name, "Provide --model and --run-name when preset='custom'"
        specs = [
            {
                "model": model,
                "run_name": run_name,
                "label_mode": label_mode,
                "lr": lr,
                "head_lr": head_lr,
                "max_tokens": max_tokens,
                "grad_checkpoint": grad_checkpoint,
            }
        ]

    handles = []
    for sp in specs:
        print(f"Spawning {len(fold_list)} folds: {sp['model']} ({sp['label_mode']}) -> {sp['run_name']}", flush=True)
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
        fold_local = ROOT / "data" / "tagger" / "v6_r2" / "runs" / rname / f"fold-{f}"
        fold_local.mkdir(parents=True, exist_ok=True)
        for fname in ("best.pt", "crf.json", "oof-predictions.jsonl", "test-predictions.jsonl", "summary.json"):
            remote_p = f"v6/{rname}/fold-{f}/{fname}"
            with (fold_local / fname).open("wb") as fp:
                for chunk in runs_vol.read_file(remote_p):
                    fp.write(chunk)
        print(f"  Downloaded {rname}/fold-{f} -> {fold_local}", flush=True)

    print("\n=== ALL V6 MODAL JOBS COMPLETE ===", flush=True)
    for s in summaries:
        print(f"  {s['run_name']:28s} fold-{s['fold']}: val={s['val']['matn_exact']:.2f}% test={s['test']['matn_exact']:.2f}%", flush=True)
