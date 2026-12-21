"""Postgres access: schema migrations and gzip-compressed bundle storage."""

import gzip
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import psycopg
from psycopg import sql

from icma.ijmes import build_search_norm

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "db" / "migrations"

BundleRow = tuple[
    str,
    str,
    str,
    int,
    int,
    int,
    int,
    int,
    int,
    str | None,
    str | None,
    str,
    str,
    bytes,
]

_UPSERT_PREFIX = (
    "INSERT INTO bundles ("
    "id, title_en, title_ar, group_id, hadith_count, book_count, chain_count, "
    "narrator_count, matn_count, suggested_cl_ar, suggested_cl_en, search_norm, "
    "generated_at, updated_at, payload_gz"
    ") VALUES "
)
_UPSERT_VALUES = "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now(), %s)"
_UPSERT_SUFFIX = (
    " ON CONFLICT (id) DO UPDATE SET "
    "title_en = EXCLUDED.title_en, "
    "title_ar = EXCLUDED.title_ar, "
    "group_id = EXCLUDED.group_id, "
    "hadith_count = EXCLUDED.hadith_count, "
    "book_count = EXCLUDED.book_count, "
    "chain_count = EXCLUDED.chain_count, "
    "narrator_count = EXCLUDED.narrator_count, "
    "matn_count = EXCLUDED.matn_count, "
    "suggested_cl_ar = EXCLUDED.suggested_cl_ar, "
    "suggested_cl_en = EXCLUDED.suggested_cl_en, "
    "search_norm = EXCLUDED.search_norm, "
    "generated_at = EXCLUDED.generated_at, "
    "updated_at = now(), "
    "payload_gz = EXCLUDED.payload_gz"
)
_UPSERT_SQL = _UPSERT_PREFIX + _UPSERT_VALUES + _UPSERT_SUFFIX
_MAX_ROWS_PER_QUERY = 250


def migrate(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply unapplied migrations in filename order, each in its own transaction."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    conn.commit()
    applied = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
    ran: list[str] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.name in applied:
            continue
        with conn.transaction():
            conn.execute(path.read_text(encoding="utf-8").encode())
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        ran.append(path.name)
    return ran


def _suggested_cl_id(payload: Mapping[str, object]) -> int | None:
    bundle = payload.get("bundle")
    if not isinstance(bundle, dict):
        return None
    cl_key = bundle.get("suggested_cl")
    if not isinstance(cl_key, str) or not cl_key.startswith("n:"):
        return None
    try:
        return int(cl_key.removeprefix("n:"))
    except ValueError:
        return None


def _suggested_cl_ar(payload: Mapping[str, object]) -> str | None:
    target_id = _suggested_cl_id(payload)
    if target_id is None:
        return None
    narrators = payload.get("narrators")
    if not isinstance(narrators, list):
        return None
    for narrator in narrators:
        if isinstance(narrator, dict) and narrator.get("id") == target_id:
            name = narrator.get("display_name_ar") or narrator.get("name_ar")
            return str(name) if name is not None else None
    return None


def bundle_row_params(
    payload: Mapping[str, object],
    *,
    narrators_en: Mapping[int, str] | None = None,
) -> BundleRow:
    bundle_id = str(payload["id"])
    title_en = str(payload["title_en"])
    title_ar = str(payload.get("title_ar") or "")
    generated_at = str(payload["generated_at"])
    source = payload["source"]
    assert isinstance(source, dict)
    selection = source["selection"]
    assert isinstance(selection, dict)
    group_id = int(selection["group_id"])
    hadiths = payload["hadiths"]
    books = payload["books"]
    chains = payload["chains"]
    narrators = payload["narrators"]
    matns = payload.get("matns")
    assert isinstance(hadiths, list)
    assert isinstance(books, list)
    assert isinstance(chains, list)
    assert isinstance(narrators, list)
    matn_count = len(matns) if isinstance(matns, list) else 0
    cl_id = _suggested_cl_id(payload)
    cl_ar = _suggested_cl_ar(payload)
    cl_en: str | None = None
    if narrators_en is not None and cl_id is not None:
        cl_en = narrators_en.get(cl_id)
    if cl_en is None:
        raw_cl_en = payload.get("suggested_cl_en")
        if isinstance(raw_cl_en, str) and raw_cl_en:
            cl_en = raw_cl_en
    search_norm = build_search_norm(title_en, cl_en, title_ar, cl_ar, bundle_id)
    raw = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload_gz = gzip.compress(raw, compresslevel=6)
    return (
        bundle_id,
        title_en,
        title_ar,
        group_id,
        len(hadiths),
        len(books),
        len(chains),
        len(narrators),
        matn_count,
        cl_ar,
        cl_en,
        search_norm,
        generated_at,
        payload_gz,
    )


def upsert_bundle(
    conn: psycopg.Connection,
    payload: Mapping[str, object],
    *,
    narrators_en: Mapping[int, str] | None = None,
) -> str:
    """Insert or update one gzip-compressed bundle package in Postgres. Returns the bundle slug."""
    params = bundle_row_params(payload, narrators_en=narrators_en)
    with conn.transaction():
        conn.execute(_UPSERT_SQL, params)
    return params[0]


def upsert_bundle_rows(conn: psycopg.Connection, rows: Sequence[BundleRow]) -> int:
    """Insert or update pre-compressed bundle rows using multi-row INSERTs in one transaction."""
    if not rows:
        return 0
    # Deduplicate by bundle id (keeping last occurrence) to satisfy ON CONFLICT DO UPDATE.
    deduped = list({row[0]: row for row in rows}.values())
    with conn.transaction(), conn.cursor() as cur:
        for start in range(0, len(deduped), _MAX_ROWS_PER_QUERY):
            chunk = deduped[start : start + _MAX_ROWS_PER_QUERY]
            query = (
                sql.SQL(_UPSERT_PREFIX)
                + sql.SQL(", ").join(sql.SQL(_UPSERT_VALUES) for _ in chunk)
                + sql.SQL(_UPSERT_SUFFIX)
            )
            params: list[object] = []
            for row in chunk:
                params.extend(row)
            cur.execute(query, params)
    return len(deduped)


def upsert_bundles_batch(
    conn: psycopg.Connection,
    payloads: Sequence[Mapping[str, object]],
    *,
    narrators_en: Mapping[int, str] | None = None,
) -> int:
    """Insert or update a batch of gzip-compressed bundles in one transaction."""
    if not payloads:
        return 0
    rows = [bundle_row_params(p, narrators_en=narrators_en) for p in payloads]
    return upsert_bundle_rows(conn, rows)
