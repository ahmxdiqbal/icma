"""Command line entry point: python -m icma.cli {export,extract-matns,score-wording,migrate}."""

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

from icma.analysis.tagger import (
    apply_matn_spans,
    load_predictions,
    matn_spans_of,
    run_tagger,
)
from icma.bundle import Bundle, build_bundle, to_paths
from icma.corrections import Correction, apply_corrections, load_corrections
from icma.export import PackageMeta, package_json
from icma.models import HadithType, NarratorLink, Span, Tradition
from icma.sources.hadith_kg import HadithKgReader

PROPHETIC = {HadithType.MARFU, HadithType.QUDSI}


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())


def _add_selection(command: argparse.ArgumentParser) -> None:
    command.add_argument("--db", type=Path, required=True, help="path to hadith-kg.db")
    command.add_argument("--group", type=int, required=True, help="hadith-kg meaning group id")
    command.add_argument(
        "--anchors", type=_int_list, required=True, help="narrator ids, comma list"
    )
    command.add_argument("--corrections", type=Path, help="corrections JSON for this source")
    command.add_argument("--id", required=True, help="package slug")
    command.add_argument("--title", required=True, help="English title")


def _add_tagger_options(command: argparse.ArgumentParser, *, default_enabled: bool) -> None:
    command.add_argument(
        "--tagger-predictions",
        type=Path,
        help="pre-computed JSONL from train/predict_ensemble.py",
    )
    command.add_argument(
        "--tagger-runs",
        type=Path,
        nargs="+",
        help="override tagger model directory(ies) (defaults to camelbert-ca-v6-student)",
    )
    if default_enabled:
        command.add_argument(
            "--no-tagger",
            action="store_true",
            help="skip the local v6 tagger and use wording rules alone",
        )
    else:
        command.add_argument(
            "--tagger",
            action="store_true",
            help="run the local v6 tagger to populate clean matn_span offsets",
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="icma")
    sub = parser.add_subparsers(dest="command", required=True)

    export_cmd = sub.add_parser("export", help="export one bundle as a JSON package")
    _add_selection(export_cmd)
    _add_tagger_options(export_cmd, default_enabled=False)
    export_cmd.add_argument("--out", type=Path, required=True)

    extract_cmd = sub.add_parser(
        "extract-matns", help="run Stage 1 (v6 tagger + wording rules + variants) locally"
    )
    _add_selection(extract_cmd)
    _add_tagger_options(extract_cmd, default_enabled=True)
    extract_cmd.add_argument("--work-dir", type=Path, required=True, help="tagger cache directory")
    extract_cmd.add_argument("--out", type=Path, required=True, help="JSON summary to write")

    wording_cmd = sub.add_parser("score-wording", help="score wording extraction against gold")
    wording_cmd.add_argument("--db", type=Path, required=True, help="path to hadith-kg.db")
    wording_cmd.add_argument(
        "--tagger-predictions",
        type=Path,
        help="optional JSONL from train/predict_ensemble.py to evaluate tagger + wording rules",
    )
    wording_cmd.add_argument(
        "gold", type=Path, nargs="+", help="gold files (eval/gold/chain-wording)"
    )
    wording_cmd.add_argument("--show", action="store_true", help="print every disagreement")

    db_help = "Postgres URL; defaults to $DATABASE_URL_UNPOOLED, then $DATABASE_URL"
    migrate_cmd = sub.add_parser("migrate", help="apply database migrations")
    migrate_cmd.add_argument("--database-url", help=db_help)
    return parser


def load_corrected(
    db: Path, group: int, anchors: tuple[int, ...], corrections_path: Path | None
) -> tuple[Tradition, list[Correction]]:
    """Load a tradition, apply corrections, and fetch any narrators the corrections introduce."""
    reader = HadithKgReader(db)
    try:
        tradition = reader.load_tradition(group, anchors)
        corrections = load_corrections(corrections_path) if corrections_path else []
        chains, applied = apply_corrections(tradition.chains, corrections)
        linked = {k.narrator_id for c in chains for k in c.links if isinstance(k, NarratorLink)}
        missing = sorted(linked - {n.id for n in tradition.narrators})
        narrators = sorted(
            [*tradition.narrators, *reader.load_narrators(missing)], key=lambda n: n.id
        )
    finally:
        reader.close()
    return replace(tradition, chains=tuple(chains), narrators=tuple(narrators)), applied


def bundle_of(tradition: Tradition) -> Bundle:
    prophetic_hadiths = {h.id for h in tradition.hadiths if h.type in PROPHETIC}
    prophetic_chains = {c.id for c in tradition.chains if c.hadith_id in prophetic_hadiths}
    paths, warnings = to_paths(tradition.chains, prophetic_chains)
    return build_bundle(paths, warnings)


def _resolve_matn_spans(
    args: argparse.Namespace, tradition: Tradition, cache_path: Path | None
) -> dict[int, tuple[Span, ...]] | None:
    if getattr(args, "tagger_predictions", None) is not None:
        return matn_spans_of(load_predictions(args.tagger_predictions))
    if getattr(args, "no_tagger", False) or cache_path is None:
        return None
    preds = run_tagger(
        args.db,
        [h.id for h in tradition.hadiths],
        cache_path,
        runs=getattr(args, "tagger_runs", None),
    )
    return matn_spans_of(preds)


def export(args: argparse.Namespace) -> None:
    tradition, applied = load_corrected(args.db, args.group, args.anchors, args.corrections)
    cache_path = args.out.with_suffix(".tagger.jsonl") if args.tagger else None
    matn_spans = _resolve_matn_spans(args, tradition, cache_path)
    if matn_spans is not None:
        tradition = apply_matn_spans(tradition, matn_spans)
    bundle = bundle_of(tradition)
    meta = PackageMeta(args.id, args.title, args.group, args.anchors)
    package = package_json(meta, tradition, bundle, applied)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(package, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"wrote {args.out}: {len(tradition.hadiths)} hadith, {len(tradition.chains)} chains "
        f"({len(bundle.paths)} in bundle), {len(tradition.narrators)} narrators, "
        f"{len(applied)} corrections; suggested CL {bundle.suggested_cl}"
    )


def extract_matns(args: argparse.Namespace) -> None:
    from icma.analysis.variants import group_variants, wording_chain_texts

    tradition, _ = load_corrected(args.db, args.group, args.anchors, args.corrections)
    matn_spans = _resolve_matn_spans(args, tradition, args.work_dir / "tagger-predictions.jsonl")
    texts, warnings = wording_chain_texts(tradition, matn_spans)
    variants = group_variants(texts)
    payload = {
        "package_id": args.id,
        "hadiths": len(tradition.hadiths),
        "chains": len(tradition.chains),
        "extracted": sum(1 for t in texts if t.source == "extracted"),
        "inherited": sum(1 for t in texts if t.source == "inherited"),
        "missing": sum(1 for t in texts if t.source == "missing"),
        "variants": [asdict(v) for v in variants],
        "chain_texts": [asdict(t) for t in texts],
        "warnings": warnings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"wrote {args.out}: {payload['extracted']} extracted, {payload['inherited']} inherited, "
        f"{payload['missing']} missing -> {len(variants)} variants, {len(warnings)} warnings"
    )


def score_wording(args: argparse.Namespace) -> None:
    from icma.wording_eval import load_gold, load_selection, score

    matn_spans = (
        matn_spans_of(load_predictions(args.tagger_predictions))
        if args.tagger_predictions
        else None
    )
    chains = correct = entries = entries_correct = 0
    for path in args.gold:
        gold = load_gold(path)
        result = score(gold, load_selection(gold, args.db, path.resolve().parents[3]), matn_spans)
        chains, correct = chains + result.chains, correct + result.correct
        entries, entries_correct = (
            entries + result.entries,
            entries_correct + result.entries_correct,
        )
        print(
            f"{path.stem}: {result.correct}/{result.chains} chains, "
            f"{result.entries_correct}/{result.entries} entries fully right"
        )
        for error in result.errors if args.show else []:
            print(
                f"  hadith {error.hadith_id} chain {error.chain_id}: " + "; ".join(error.problems)
            )
    print(f"total: {correct}/{chains} chains, {entries_correct}/{entries} entries fully right")


def _database_url(explicit: str | None) -> str:
    url = explicit or os.environ.get("DATABASE_URL_UNPOOLED") or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("no database URL: pass --database-url or set DATABASE_URL_UNPOOLED")
    return url


def migrate(args: argparse.Namespace) -> None:
    import psycopg

    from icma.db import migrate as run_migrations

    with psycopg.connect(_database_url(args.database_url)) as conn:
        ran = run_migrations(conn)
    print(f"applied {len(ran)} migration(s): {', '.join(ran) or 'none pending'}")


def main() -> None:
    args = _parser().parse_args()
    if args.command == "export":
        export(args)
    elif args.command == "extract-matns":
        extract_matns(args)
    elif args.command == "score-wording":
        score_wording(args)
    elif args.command == "migrate":
        migrate(args)


if __name__ == "__main__":
    main()
