"""Fast parallel bulk builder & Postgres uploader for all ~20K meaning groups in hadith-kg.db."""

from __future__ import annotations

import gzip
import json
import multiprocessing
import os
import sqlite3
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import psycopg

from icma.analysis.tagger import apply_matn_spans
from icma.analysis.variants import group_variants, wording_chain_texts
from icma.bundle import build_bundle, to_paths
from icma.db import BundleRow, bundle_row_params, upsert_bundle_rows, upsert_bundles_batch
from icma.export import PackageMeta, package_json
from icma.models import (
    Book,
    Chain,
    GapLink,
    Hadith,
    HadithType,
    Link,
    Mention,
    Narrator,
    NarratorLink,
    Span,
    Tradition,
)
from icma.sources.hadith_kg import GAP_RAWI_IDS, _drop_unknown_mentions, _hadith

PROPHETIC = {HadithType.MARFU, HadithType.QUDSI}
_MAX_BATCH_GZ_BYTES = 4 * 1024 * 1024  # flush at 4 MiB compressed payload to keep RTTs snappy
_DB_SIZE_CHECK_INTERVAL = 2500
_DB_SIZE_HARD_LIMIT_BYTES = 465 * 1024 * 1024  # stop safely below Neon's 512 MB free-tier cap

BuildResult = (
    tuple[Literal["ok"], BundleRow] | tuple[Literal["skip"], int] | tuple[Literal["err"], int, str]
)


def _short_ar_title(text: str, max_chars: int = 120) -> str:
    clean = " ".join(text.split()).strip()
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0]
    return (cut or clean[:max_chars]) + "…"


def load_corpus_matn_spans(path: Path) -> dict[int, tuple[Span, ...]]:
    """Load compact Modal output (`{"id": hid, "s": [[start, end], ...], "c": conf}`)."""
    spans_by_id: dict[int, tuple[Span, ...]] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if "id" in raw and "s" in raw:
                hid = int(raw["id"])
                spans = tuple(Span(int(a), int(b)) for a, b in raw["s"] if int(b) > int(a))
            else:
                hid = int(raw["hadith_id"])
                spans = tuple(
                    Span(int(s["char_start"]), int(s["char_end"]))
                    for s in raw.get("matn_spans", ())
                    if int(s["char_end"]) > int(s["char_start"])
                )
            if spans:
                spans_by_id[hid] = spans
    return spans_by_id


def _load_static_tables(
    conn: sqlite3.Connection,
) -> tuple[dict[int, Book], dict[int, Narrator], dict[int, str]]:
    books: dict[int, Book] = {}
    for r in conn.execute(
        "SELECT id, name, author_name, author_death_year, tasnif, dar, city, tabaa FROM books"
    ):
        books[int(r[0])] = Book(
            id=int(r[0]),
            title_ar=str(r[1]),
            author_ar=str(r[2]),
            author_death_ah=int(r[3]) if isinstance(r[3], int) else None,
            category_ar=str(r[4]),
            publisher_ar=str(r[5]).strip() or None if r[5] is not None else None,
            city_ar=str(r[6]).strip() or None if r[6] is not None else None,
            printing_ar=str(r[7]).strip() or None if r[7] is not None else None,
        )

    narrators: dict[int, Narrator] = {}
    for r in conn.execute(
        """SELECT id, name, nickname, tabaka, rank_no, rank, death_year, death_year_raw, iqama,
                  has_tadlis, has_ikhtilat, is_bukhari, is_muslim, is_stub
           FROM rawis"""
    ):
        name = str(r[1])
        nick = str(r[2]).strip() if r[2] is not None else ""
        narrators[int(r[0])] = Narrator(
            id=int(r[0]),
            name_ar=name,
            display_name_ar=nick or name,
            tabaqa=int(r[3]),
            grade_code=int(r[4]),
            grade_ar=str(r[5]).strip() or None if r[5] is not None else None,
            death_ah=int(r[6]) if isinstance(r[6], int) else None,
            death_ah_raw=str(r[7]).strip() or None if r[7] is not None else None,
            residence_ar=str(r[8]).strip() or None if r[8] is not None else None,
            has_tadlis=bool(r[9]),
            has_ikhtilat=bool(r[10]),
            in_bukhari=bool(r[11]),
            in_muslim=bool(r[12]),
            is_stub=bool(r[13]),
        )

    titles_ar: dict[int, str] = {}
    for gid, nass in conn.execute("SELECT id, nass FROM meaning_groups WHERE id > 0"):
        if nass:
            titles_ar[int(gid)] = _short_ar_title(str(nass))

    return books, narrators, titles_ar


def _load_int_str_map(path: Path | None) -> dict[int, str]:
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return {int(k): v.strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def _build_group_package(
    group_id: int,
    title_ar: str,
    chains: list[Chain],
    hadiths: list[Hadith],
    all_books: Mapping[int, Book],
    all_narrators: Mapping[int, Narrator],
    matn_spans: Mapping[int, tuple[Span, ...]],
    generated_at: datetime,
    *,
    title_en: str = "",
) -> dict[str, object]:
    nids = {
        link.narrator_id for c in chains for link in c.links if isinstance(link, NarratorLink)
    } | {m.narrator_id for h in hadiths for m in h.mentions if m.narrator_id is not None}
    narrators = tuple(all_narrators[nid] for nid in sorted(nids) if nid in all_narrators)
    known = {n.id for n in narrators}
    fixed_hadiths = tuple(_drop_unknown_mentions(h, known) for h in hadiths)
    book_ids = sorted({h.book_id for h in fixed_hadiths if h.book_id in all_books})
    books = tuple(all_books[bid] for bid in book_ids)
    tradition = Tradition(books, narrators, fixed_hadiths, tuple(chains))

    group_spans = {h.id: spans for h in fixed_hadiths if (spans := matn_spans.get(h.id))}
    texts, _ = wording_chain_texts(tradition, group_spans or None)
    matns = group_variants(texts)
    if group_spans:
        tradition = apply_matn_spans(tradition, group_spans)

    prophetic_hadiths = {h.id for h in tradition.hadiths if h.type in PROPHETIC}
    prophetic_chains = {c.id for c in tradition.chains if c.hadith_id in prophetic_hadiths}
    paths, warnings = to_paths(tradition.chains, prophetic_chains)
    bundle = build_bundle(paths, warnings)

    meta = PackageMeta(
        id=f"g-{group_id}",
        title_en=title_en,
        title_ar=title_ar or f"Group {group_id}",
        group_id=group_id,
        anchor_narrator_ids=(),
    )
    return package_json(meta, tradition, bundle, (), generated_at=generated_at, matns=matns)


@dataclass(slots=True)
class _WorkerState:
    conn: sqlite3.Connection
    books: dict[int, Book]
    narrators: dict[int, Narrator]
    titles_ar: dict[int, str]
    matn_spans: dict[int, tuple[Span, ...]]
    generated_at: datetime
    titles_en: dict[int, str]
    narrators_en: dict[int, str]


_WORKER_STATE: _WorkerState | None = None


def _open_worker_state(
    db_path: Path,
    matns_path: Path,
    generated_at: datetime,
    titles_en_path: Path | None = None,
    narrators_en_path: Path | None = None,
) -> _WorkerState:
    conn = sqlite3.connect(f"file:{db_path}?immutable=1", uri=True)
    books, narrators, titles_ar = _load_static_tables(conn)
    matn_spans = load_corpus_matn_spans(matns_path)
    titles_en = _load_int_str_map(titles_en_path)
    narrators_en = _load_int_str_map(narrators_en_path)
    return _WorkerState(
        conn, books, narrators, titles_ar, matn_spans, generated_at, titles_en, narrators_en
    )


def _worker_init(
    db_path_str: str,
    matns_path_str: str,
    generated_at_iso: str,
    titles_en_str: str,
    narrators_en_str: str,
) -> None:
    global _WORKER_STATE
    _WORKER_STATE = _open_worker_state(
        Path(db_path_str),
        Path(matns_path_str),
        datetime.fromisoformat(generated_at_iso),
        Path(titles_en_str) if titles_en_str else None,
        Path(narrators_en_str) if narrators_en_str else None,
    )


def _build_group_row(state: _WorkerState, gid: int) -> BuildResult:
    try:
        sq = state.conn
        sanad_rows = sq.execute(
            """SELECT s.id, s.hadith_id, s.hukum
               FROM sanads s
               JOIN hadiths h ON h.id = s.hadith_id
               WHERE h.group_id = ?
               ORDER BY s.id""",
            (gid,),
        ).fetchall()
        if not sanad_rows:
            return ("skip", gid)

        sanad_links: dict[int, list[Link]] = defaultdict(list)
        for sid, rid in sq.execute(
            """SELECT sr.sanad_id, sr.rawi_id
               FROM sanad_rawis sr
               JOIN sanads s ON s.id = sr.sanad_id
               JOIN hadiths h ON h.id = s.hadith_id
               WHERE h.group_id = ?
               ORDER BY sr.sanad_id, sr.pos DESC""",
            (gid,),
        ):
            rid_i = int(rid)
            gap = GAP_RAWI_IDS.get(rid_i)
            sanad_links[int(sid)].append(GapLink(gap) if gap else NarratorLink(rid_i))

        chains = [
            Chain(
                id=int(sid),
                hadith_id=int(hid),
                grade_ar=str(hukum),
                links=tuple(sanad_links.get(int(sid), ())),
            )
            for sid, hid, hukum in sanad_rows
        ]
        chained_hids = {c.hadith_id for c in chains}

        hadith_mentions: dict[int, list[Mention]] = defaultdict(list)
        for hid, rid, start, end in sq.execute(
            """SELECT hr.hadith_id, hr.rawi_id, hr.start, hr.end
               FROM hadith_rawis hr
               JOIN hadiths h ON h.id = hr.hadith_id
               WHERE h.group_id = ?
               ORDER BY hr.hadith_id, hr.seq""",
            (gid,),
        ):
            hid_i = int(hid)
            if hid_i not in chained_hids:
                continue
            rid_opt = int(rid) if isinstance(rid, int) else None
            narrator = None if rid_opt is None or rid_opt in GAP_RAWI_IDS else rid_opt
            hadith_mentions[hid_i].append(Mention(Span(int(start), int(end)), narrator))

        hadiths: list[Hadith] = []
        for r in sq.execute(
            """SELECT id, book_id, no_inbook, page_no, type_no, matn, nass, matn_start, matn_end
               FROM hadiths
               WHERE group_id = ?
               ORDER BY id""",
            (gid,),
        ):
            hid_i = int(r[0])
            if hid_i not in chained_hids:
                continue
            hadiths.append(_hadith(r, tuple(hadith_mentions.pop(hid_i, ()))))

        if not hadiths:
            return ("skip", gid)

        pkg = _build_group_package(
            gid,
            state.titles_ar.get(gid, ""),
            chains,
            hadiths,
            state.books,
            state.narrators,
            state.matn_spans,
            state.generated_at,
            title_en=state.titles_en.get(gid, ""),
        )
        return ("ok", bundle_row_params(pkg, narrators_en=state.narrators_en or None))
    except Exception as exc:
        return ("err", gid, str(exc))


def _worker_build_group(gid: int) -> BuildResult:
    assert _WORKER_STATE is not None
    return _build_group_row(_WORKER_STATE, gid)


def _iter_built_groups(
    group_ids: list[int],
    db_path: Path,
    matns_path: Path,
    generated_at: datetime,
    workers: int,
    *,
    titles_en_path: Path | None = None,
    narrators_en_path: Path | None = None,
) -> Iterator[BuildResult]:
    if workers <= 1 or len(group_ids) <= 4:
        state = _open_worker_state(
            db_path, matns_path, generated_at, titles_en_path, narrators_en_path
        )
        try:
            for gid in group_ids:
                yield _build_group_row(state, gid)
        finally:
            state.conn.close()
        return

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(
        processes=workers,
        initializer=_worker_init,
        initargs=(
            str(db_path),
            str(matns_path),
            generated_at.isoformat(timespec="seconds"),
            str(titles_en_path) if titles_en_path is not None else "",
            str(narrators_en_path) if narrators_en_path is not None else "",
        ),
    ) as pool:
        yield from pool.imap_unordered(_worker_build_group, group_ids, chunksize=1)


def _db_size_bytes(pg: psycopg.Connection) -> int:
    row = pg.execute("SELECT pg_database_size(current_database())").fetchone()
    return int(row[0]) if row is not None else 0


def upload_corpus(
    db_path: Path,
    matns_path: Path,
    database_url: str,
    *,
    seed_dir: Path | None = None,
    titles_en_path: Path | None = None,
    narrators_en_path: Path | None = None,
    batch_size: int = 150,
    skip_existing: bool = False,
    limit: int | None = None,
    workers: int | None = None,
) -> dict[str, int]:
    """Build and upload all meaning groups from hadith-kg.db + v6 matns to Postgres."""
    t0 = time.time()
    n_workers = workers if workers is not None and workers > 0 else (os.cpu_count() or 4)
    generated_at = datetime.now(UTC)
    titles_en = _load_int_str_map(titles_en_path)
    narrators_en = _load_int_str_map(narrators_en_path)

    sq = sqlite3.connect(f"file:{db_path}?immutable=1", uri=True)
    try:
        titles_ar: dict[int, str] = {
            int(gid): _short_ar_title(str(nass))
            for gid, nass in sq.execute("SELECT id, nass FROM meaning_groups WHERE id > 0")
            if nass
        }
        all_groups = [
            int(gid)
            for (gid,) in sq.execute(
                """SELECT h.group_id
                   FROM hadiths h
                   JOIN sanads s ON s.hadith_id = h.id
                   WHERE h.group_id IS NOT NULL AND h.group_id > 0
                   GROUP BY h.group_id
                   ORDER BY COUNT(s.id) DESC, h.group_id ASC"""
            )
        ]
    finally:
        sq.close()
    print(
        f"Indexed {len(all_groups):,} groups with chains in {time.time() - t0:.2f}s "
        f"(workers={n_workers})",
        flush=True,
    )

    seeded_group_ids: set[int] = set()
    with psycopg.connect(database_url, autocommit=True) as pg:
        existing_ids: set[str] = set()
        if skip_existing:
            existing_ids = {str(r[0]) for r in pg.execute("SELECT id FROM bundles")}
            print(f"Found {len(existing_ids):,} existing bundles in Postgres", flush=True)

        # 1. Upload curated seed bundles first (e.g. ubada-khudhu-anni with English titles & fixes).
        seed_uploaded = 0
        if seed_dir is not None and seed_dir.is_dir():
            seed_payloads: list[dict[str, object]] = []
            for p in sorted(seed_dir.glob("*.json")):
                payload = json.loads(p.read_text(encoding="utf-8"))
                gid = int(payload["source"]["selection"]["group_id"])
                seeded_group_ids.add(gid)
                if not payload.get("title_ar") and gid in titles_ar:
                    payload["title_ar"] = titles_ar[gid]
                if not payload.get("title_en") and gid in titles_en:
                    payload["title_en"] = titles_en[gid]
                if skip_existing and str(payload["id"]) in existing_ids:
                    continue
                seed_payloads.append(payload)
            if seed_payloads:
                seed_uploaded = upsert_bundles_batch(
                    pg, seed_payloads, narrators_en=narrators_en or None
                )
            print(
                f"Curated seed bundles: {seed_uploaded} uploaded "
                f"({len(seeded_group_ids)} curated group IDs reserved)",
                flush=True,
            )

        ordered_groups = [gid for gid in all_groups if gid not in seeded_group_ids]
        if limit is not None:
            ordered_groups = ordered_groups[:limit]

        skipped = 0
        todo_groups: list[int] = []
        for gid in ordered_groups:
            if skip_existing and f"g-{gid}" in existing_ids:
                skipped += 1
            else:
                todo_groups.append(gid)

        print(
            f"Building {len(todo_groups):,} groups "
            f"(skipped_existing={skipped:,}) across {n_workers} worker(s)...",
            flush=True,
        )

        uploaded = seed_uploaded
        failed = 0
        batch: list[BundleRow] = []
        batch_bytes = 0
        total_gz_bytes = 0
        next_size_check = _DB_SIZE_CHECK_INTERVAL
        t_build = time.time()

        def flush_batch(done_count: int) -> bool:
            nonlocal uploaded, batch_bytes, next_size_check
            if not batch:
                return True
            uploaded += upsert_bundle_rows(pg, batch)
            batch.clear()
            batch_bytes = 0
            dt = time.time() - t_build
            built_now = uploaded - seed_uploaded
            rate = built_now / max(dt, 0.1)
            gz_mb = total_gz_bytes / (1024 * 1024)
            size_note = ""
            if built_now >= next_size_check:
                next_size_check = built_now + _DB_SIZE_CHECK_INTERVAL
                db_bytes = _db_size_bytes(pg)
                db_mb = db_bytes / (1024 * 1024)
                size_note = f", pg_db={db_mb:.1f} MB"
                if db_bytes >= _DB_SIZE_HARD_LIMIT_BYTES:
                    print(
                        f"  [stop] Postgres DB size {db_mb:.1f} MB reached safety limit "
                        f"at uploaded={uploaded:,}; pausing upload!",
                        flush=True,
                    )
                    return False
            print(
                f"  progress: {done_count:,}/{len(todo_groups):,} "
                f"(uploaded={uploaded:,}, skipped={skipped:,}, failed={failed}, "
                f"gz={gz_mb:.1f} MB, {rate:.1f}/s{size_note})",
                flush=True,
            )
            return True

        for done, result in enumerate(
            _iter_built_groups(
                todo_groups,
                db_path,
                matns_path,
                generated_at,
                n_workers,
                titles_en_path=titles_en_path,
                narrators_en_path=narrators_en_path,
            ),
            start=1,
        ):
            if result[0] == "skip":
                skipped += 1
                continue
            if result[0] == "err":
                failed += 1
                print(f"[warn] group {result[1]} failed: {result[2]}", flush=True)
                continue
            row = result[1]
            row_gz = len(row[-1])
            batch.append(row)
            batch_bytes += row_gz
            total_gz_bytes += row_gz
            if (len(batch) >= batch_size or batch_bytes >= _MAX_BATCH_GZ_BYTES) and not flush_batch(
                done
            ):
                break

        if batch:
            flush_batch(len(todo_groups))

        final_db_mb = _db_size_bytes(pg) / (1024 * 1024)

    total_dt = time.time() - t0
    print(
        f"Done in {total_dt:.1f}s: uploaded={uploaded:,}, skipped={skipped:,}, "
        f"failed={failed}, payload_gz={total_gz_bytes / (1024 * 1024):.1f} MB, "
        f"pg_db={final_db_mb:.1f} MB",
        flush=True,
    )
    return {"uploaded": uploaded, "skipped": skipped, "failed": failed}
