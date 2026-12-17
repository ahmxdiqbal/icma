"""Run 5x CAMeLBERT-CA v6 -> 1x Single CAMeLBERT-CA Student Distillation on Modal (1x L4 GPU).

Usage:
  ./train/.venv/bin/modal run train/modal_distill_v6.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = modal.App("icma-distill-v6-student")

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
    .add_local_file(ROOT / "train" / "distill_v6_worker.py", "/app/distill_v6_worker.py")
    .add_local_file(ROOT / "data" / "tagger" / "v6_r2" / "train.jsonl", "/data/train.jsonl")
    .add_local_file(ROOT / "data" / "tagger" / "v6_r2" / "test.jsonl", "/data/test.jsonl")
    .add_local_file(
        ROOT / "data" / "tagger" / "v6_r2" / "distill_pool_36k.jsonl.gz",
        "/data/distill_pool_36k.jsonl.gz",
    )
)


@APP.function(
    image=IMAGE,
    gpu="L4",
    timeout=5400,
    volumes={"/hf-cache": hf_vol, "/runs": runs_vol},
)
def distill_student_on_l4(
    epochs: int = 4,
    min_teacher_conf: float = 0.65,
    gold_upsample: int = 3,
    lr: float = 4e-5,
    head_lr: float = 8e-4,
) -> dict:
    out_dir = Path("/runs/v6_student/camelbert-ca-v6-student")
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = Path("/runs/v6/camelbert-ca-v6-biomatn")

    cmd = [
        sys.executable,
        "/app/distill_v6_worker.py",
        "--model", "CAMeL-Lab/bert-base-arabic-camelbert-ca",
        "--teacher-dir", str(teacher_dir),
        "--gold-train", "/data/train.jsonl",
        "--test", "/data/test.jsonl",
        "--pool-gz", "/data/distill_pool_36k.jsonl.gz",
        "--out", str(out_dir),
        "--epochs", str(epochs),
        "--min-teacher-conf", str(min_teacher_conf),
        "--gold-upsample", str(gold_upsample),
        "--lr", str(lr),
        "--head-lr", str(head_lr),
    ]
    print(f"[modal distill] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    hf_vol.commit()
    runs_vol.commit()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return summary


@APP.local_entrypoint()
def main(
    epochs: int = 4,
    min_teacher_conf: float = 0.65,
    gold_upsample: int = 3,
) -> None:
    print("Launching 5x CAMeLBERT-CA v6 -> 1x Single Student Distillation on 1x Modal L4 GPU...", flush=True)
    summary = distill_student_on_l4.remote(
        epochs=epochs,
        min_teacher_conf=min_teacher_conf,
        gold_upsample=gold_upsample,
    )
    print(
        f"Remote distillation complete! Test exact matn = {summary['test']['matn_exact']:.2f}% "
        f"(elapsed {summary['elapsed_sec']}s). Downloading Student checkpoint...",
        flush=True,
    )

    local_dir = ROOT / "data" / "tagger" / "v6_r2" / "runs" / "camelbert-ca-v6-student"
    local_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best.pt", "crf.json", "test-predictions.jsonl", "summary.json"):
        remote_p = f"v6_student/camelbert-ca-v6-student/{fname}"
        with (local_dir / fname).open("wb") as fp:
            for chunk in runs_vol.read_file(remote_p):
                fp.write(chunk)
    print(f"Downloaded single distilled Student -> {local_dir}", flush=True)
