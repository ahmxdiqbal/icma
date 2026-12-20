"""Bridge between the lightweight `pipeline/` package and the local v6 neural matn tagger.

The tagger checkpoints and PyTorch live in `train/.venv` and `data/tagger/`. This module loads
JSONL predictions written by `train/predict_ensemble.py` and invokes it on demand with disk caching
so `pipeline/` stays free of heavy ML dependencies while Stage 1 runs locally for $0.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from icma.models import Span, Tradition

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TRAIN_PYTHON = REPO_ROOT / "train" / ".venv" / "bin" / "python"
DEFAULT_PREDICT_SCRIPT = REPO_ROOT / "train" / "predict_ensemble.py"
DEFAULT_TAGGER_RUN = REPO_ROOT / "data" / "tagger" / "v6_r2" / "runs" / "camelbert-ca-v6-student"


@dataclass(frozen=True, slots=True)
class TaggerPrediction:
    hadith_id: int
    matn_spans: tuple[Span, ...]
    matn_conf: float
    route: str


def load_predictions(path: Path) -> dict[int, TaggerPrediction]:
    """Load `predict_ensemble.py` JSONL output keyed by hadith id."""
    predictions: dict[int, TaggerPrediction] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            hid = int(raw["hadith_id"])
            spans = tuple(
                Span(int(s["char_start"]), int(s["char_end"]))
                for s in raw.get("matn_spans", ())
                if int(s["char_end"]) > int(s["char_start"])
            )
            predictions[hid] = TaggerPrediction(
                hadith_id=hid,
                matn_spans=spans,
                matn_conf=float(raw.get("matn_conf", 1.0)),
                route=str(raw.get("route", "local_auto")),
            )
    return predictions


def matn_spans_of(
    predictions: Mapping[int, TaggerPrediction],
) -> dict[int, tuple[Span, ...]]:
    return {hid: pred.matn_spans for hid, pred in predictions.items()}


def apply_matn_spans(tradition: Tradition, matn_spans: Mapping[int, Sequence[Span]]) -> Tradition:
    """Replace each hadith's `matn_span` with the tagger's primary span when available."""
    updated = tuple(
        replace(h, matn_span=spans[0]) if (spans := matn_spans.get(h.id)) else h
        for h in tradition.hadiths
    )
    return replace(tradition, hadiths=updated)


def run_tagger(
    db: Path,
    hadith_ids: Sequence[int],
    cache_path: Path,
    *,
    runs: Sequence[Path] | None = None,
    train_python: Path = DEFAULT_TRAIN_PYTHON,
    predict_script: Path = DEFAULT_PREDICT_SCRIPT,
) -> dict[int, TaggerPrediction]:
    """Return predictions for `hadith_ids`, running the local v6 tagger only for uncached ids."""
    wanted = sorted({int(hid) for hid in hadith_ids})
    cached = load_predictions(cache_path) if cache_path.exists() else {}
    missing = [hid for hid in wanted if hid not in cached]
    if not missing:
        return {hid: cached[hid] for hid in wanted}

    run_dirs = list(runs) if runs else [DEFAULT_TAGGER_RUN]
    for required, label in (
        (train_python, "train virtualenv python"),
        (predict_script, "tagger inference script"),
        *((r, "tagger model directory") for r in run_dirs),
    ):
        if not required.exists():
            raise RuntimeError(
                f"missing {label}: {required}. Pass --tagger-predictions <jsonl> "
                "or --no-tagger to run rules only."
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="icma-tagger-") as tmp_dir:
        tmp = Path(tmp_dir)
        id_file = tmp / "ids.txt"
        batch_out = tmp / "preds.jsonl"
        id_file.write_text("\n".join(str(hid) for hid in missing) + "\n", encoding="utf-8")
        cmd = [
            str(train_python),
            str(predict_script),
            "--db",
            str(db),
            "--runs",
            *(str(r) for r in run_dirs),
            "--id-file",
            str(id_file),
            "--out",
            str(batch_out),
        ]
        subprocess.run(cmd, check=True)
        new_lines = [
            line for line in batch_out.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if cache_path.exists():
            existing_lines = [
                line for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            new_ids = {int(json.loads(line)["hadith_id"]) for line in new_lines}
            merged = [
                line for line in existing_lines if int(json.loads(line)["hadith_id"]) not in new_ids
            ] + new_lines
        else:
            merged = new_lines
        cache_path.write_text("\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")

    refreshed = load_predictions(cache_path)
    return {hid: refreshed[hid] for hid in wanted if hid in refreshed}
