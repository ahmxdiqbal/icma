"""Fast batched Postgres updater for English bundle titles, CL names, and search_norm.

Updates metadata columns on `bundles` directly without touching or decompressing `payload_gz`,
then runs `VACUUM (ANALYZE) bundles;` so dead heap tuples are reclaimed immediately.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import psycopg
from psycopg import sql

from icma.ijmes import build_search_norm

ExistingBundleRow = tuple[str, int, str, str, str | None]
EnglishUpdateRow = tuple[str, str, str | None, str]

_DEFAULT_BATCH_SIZE = 500
_UPDATE_PREFIX = (
    "UPDATE bundles AS b SET "
    "title_en = v.title_en, "
    "suggested_cl_en = v.cl_en, "
    "search_norm = v.search_norm, "
    "updated_at = now() "
    "FROM (VALUES "
)
_UPDATE_VALUE_TUPLE = "(%s::text, %s::text, %s::text, %s::text)"
_UPDATE_SUFFIX = ") AS v(id, title_en, cl_en, search_norm) WHERE b.id = v.id"


def load_str_map(path: Path) -> dict[str, str]:
    """Load a JSON object mapping string keys to non-empty string values."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return {str(k): v for k, v in raw.items() if isinstance(v, str)}


def compute_english_update(
    row: ExistingBundleRow,
    group_titles_en: Mapping[str, str],
    display_names_en: Mapping[str, str],
) -> EnglishUpdateRow:
    """Compute `(id, title_en, suggested_cl_en, search_norm)` for one existing bundle row.

    Hand-curated non-empty `title_en` on non-`g-*` slugs is preserved.
    """
    bundle_id, group_id, existing_title_en, title_ar, suggested_cl_ar = row
    is_generated = bundle_id.startswith("g-")
    if is_generated or not existing_title_en.strip():
        candidate = group_titles_en.get(str(group_id), "")
        new_title_en = candidate.strip() if candidate.strip() else existing_title_en
    else:
        new_title_en = existing_title_en

    cl_en: str | None = None
    if suggested_cl_ar is not None:
        raw_cl = display_names_en.get(suggested_cl_ar)
        if raw_cl is None:
            raw_cl = display_names_en.get(suggested_cl_ar.strip())
        if raw_cl is not None and raw_cl.strip():
            cl_en = raw_cl.strip()

    search_norm = build_search_norm(new_title_en, cl_en, title_ar, suggested_cl_ar, bundle_id)
    return (bundle_id, new_title_en, cl_en, search_norm)


def build_update_batch_query(batch_len: int) -> sql.Composed:
    """Build a multi-row `UPDATE ... FROM (VALUES ...)` query for `batch_len` rows."""
    if batch_len <= 0:
        raise ValueError("batch_len must be positive")
    return (
        sql.SQL(_UPDATE_PREFIX)
        + sql.SQL(", ").join(sql.SQL(_UPDATE_VALUE_TUPLE) for _ in range(batch_len))
        + sql.SQL(_UPDATE_SUFFIX)
    )


def apply_english_updates(
    conn: psycopg.Connection,
    updates: Sequence[EnglishUpdateRow],
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> int:
    """Execute batched `UPDATE` statements for precomputed English metadata rows."""
    if not updates:
        return 0
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    updated = 0
    with conn.cursor() as cur:
        for start in range(0, len(updates), batch_size):
            chunk = updates[start : start + batch_size]
            query = build_update_batch_query(len(chunk))
            params: list[object] = []
            for row in chunk:
                params.extend(row)
            cur.execute(query, params)
            updated += len(chunk)
    return updated


def apply_english(
    corpus_en_dir: Path,
    database_url: str,
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    vacuum: bool = True,
) -> dict[str, int]:
    """Load English title/narrator maps and update all rows in `bundles` in Postgres."""
    t0 = time.time()
    titles_path = corpus_en_dir / "group_titles_en.json"
    display_names_path = corpus_en_dir / "display_names_en.json"
    group_titles_en = load_str_map(titles_path)
    display_names_en = load_str_map(display_names_path)

    with psycopg.connect(database_url, autocommit=True) as conn:
        raw_rows = conn.execute(
            "SELECT id, group_id, title_en, title_ar, suggested_cl_ar FROM bundles"
        ).fetchall()
        existing_rows: list[ExistingBundleRow] = [
            (
                str(r[0]),
                int(r[1]),
                str(r[2]),
                str(r[3]),
                str(r[4]) if r[4] is not None else None,
            )
            for r in raw_rows
        ]
        updates = [
            compute_english_update(row, group_titles_en, display_names_en) for row in existing_rows
        ]
        updated = apply_english_updates(conn, updates, batch_size=batch_size)
        if vacuum:
            conn.execute("VACUUM (ANALYZE) bundles;")

    titles_filled = sum(1 for row in updates if row[1].strip())
    cl_en_filled = sum(1 for row in updates if row[2] is not None)
    dt = time.time() - t0
    print(
        f"Applied English metadata in {dt:.1f}s: "
        f"updated={updated:,}/{len(existing_rows):,}, "
        f"titles_en={titles_filled:,}, suggested_cl_en={cl_en_filled:,}",
        flush=True,
    )
    return {
        "total": len(existing_rows),
        "updated": updated,
        "titles_filled": titles_filled,
        "cl_en_filled": cl_en_filled,
    }
