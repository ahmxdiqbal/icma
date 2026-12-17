"""Run tagger_v2.py folds in parallel on Modal NVIDIA L4 GPUs.

Example:
  ./train/.venv/bin/modal run train/modal_train.py \
    --model NAMAA-Space/AraModernBert-Base-V1.0 \
    --run-name aramodernbert-v5 \
    --folds 0,1,2,3,4
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-tagger-v5")

hf_vol = modal.Volume.from_name("icma-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("icma-runs", create_if_missing=True)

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
    .add_local_file(ROOT / "data" / "tagger" / "v5_locked" / "train.jsonl", "/data/train.jsonl")
    .add_local_file(ROOT / "data" / "tagger" / "v5_locked" / "test.jsonl", "/data/test.jsonl")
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
    grad_checkpoint: bool = False,
    label_mode: str = "5class",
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
        "--label-mode", str(label_mode),
    ]
    if grad_checkpoint:
        cmd.append("--grad-checkpoint")

    print(f"[modal fold {fold}] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    import json
    import shutil

    vol_fold_dir = Path(f"/runs/{run_name}/fold-{fold}")
    vol_fold_dir.mkdir(parents=True, exist_ok=True)
    for src in (tmp_out / f"fold-{fold}").iterdir():
        shutil.copy2(src, vol_fold_dir / src.name)
    hf_vol.commit()
    runs_vol.commit()

    summary_path = vol_fold_dir / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


@APP.local_entrypoint()
def main(
    model: str = "NAMAA-Space/AraModernBert-Base-V1.0",
    run_name: str = "aramodernbert-v5",
    folds: str = "0,1,2,3,4",
    epochs: int = 12,
    min_epochs: int = 4,
    patience: int = 3,
    lr: float = 4e-5,
    head_lr: float = 8e-4,
    max_pieces: int = 0,
    grad_checkpoint: bool = False,
    label_mode: str = "5class",
    no_wait: bool = False,
) -> None:
    fold_list = [int(x.strip()) for x in folds.split(",") if x.strip()]
    print(f"Launching {len(fold_list)} folds in parallel on Modal L4 GPUs: {model} ({label_mode}) -> {run_name}", flush=True)
    handles = [
        train_single_fold.spawn(
            model=model,
            run_name=run_name,
            fold=f,
            epochs=epochs,
            min_epochs=min_epochs,
            patience=patience,
            lr=lr,
            head_lr=head_lr,
            max_pieces=max_pieces,
            grad_checkpoint=grad_checkpoint,
            label_mode=label_mode,
        )
        for f in fold_list
    ]
    if no_wait:
        print(f"Spawned {len(handles)} remote fold jobs in detached mode! Safe to disconnect.", flush=True)
        for f, h in zip(fold_list, handles):
            print(f"  fold-{f}: call_id={h.object_id}", flush=True)
        return
    summaries = [h.get() for h in handles]
    print("\n=== MODAL FOLDS COMPLETE ===", flush=True)
    for s in summaries:
        print(
            f"  fold-{s['fold']} (best ep {s['best_epoch']}): "
            f"val_matn={s['val']['matn_exact']:.2f}% "
            f"test_matn={s['test']['matn_exact']:.2f}% "
            f"test_ent={s['test']['entries']:.2f}%",
            flush=True,
        )

    # Download all fold artifacts cleanly from Modal volume to local runs dir
    local_out = ROOT / "data" / "tagger" / "v5_locked" / "runs" / run_name
    local_out.mkdir(parents=True, exist_ok=True)
    for f in fold_list:
        fold_local = local_out / f"fold-{f}"
        fold_local.mkdir(parents=True, exist_ok=True)
        for fname in ("best.pt", "crf.json", "oof-predictions.jsonl", "test-predictions.jsonl", "summary.json"):
            remote_p = f"{run_name}/fold-{f}/{fname}"
            target_p = fold_local / fname
            with target_p.open("wb") as fp:
                for chunk in runs_vol.read_file(remote_p):
                    fp.write(chunk)
        print(f"Downloaded fold-{f} -> {fold_local}", flush=True)
    print(f"All folds saved locally at {local_out}", flush=True)
