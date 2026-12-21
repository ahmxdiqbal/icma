"""Integration tests against a real Postgres. Set ICMA_TEST_DATABASE_URL to run them."""

import gzip
import json
import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from icma.db import migrate, upsert_bundle, upsert_bundles_batch

ADMIN_URL = os.environ.get("ICMA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(ADMIN_URL is None, reason="ICMA_TEST_DATABASE_URL not set")


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    assert ADMIN_URL is not None
    name = f"icma_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"'.encode())
    url = psycopg.conninfo.make_conninfo(ADMIN_URL, dbname=name)
    try:
        with psycopg.connect(url) as c:
            migrate(c)
            yield c
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)'.encode())


def test_migrate_is_idempotent(conn: psycopg.Connection) -> None:
    assert migrate(conn) == []
    names = [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY name")]
    assert "0005_bundles.sql" in names


def test_upsert_bundle_inserts_and_updates(conn: psycopg.Connection) -> None:
    payload: dict[str, object] = {
        "schema_version": 1,
        "id": "sample-bundle",
        "title_en": "Sample",
        "title_ar": "خذوا عني",
        "generated_at": "2026-12-20T00:00:00+00:00",
        "source": {"selection": {"group_id": 730, "anchor_narrator_ids": [1]}},
        "books": [{}],
        "narrators": [{"id": 2, "display_name_ar": "الحسن"}],
        "hadiths": [{}],
        "chains": [{}, {}],
        "matns": [{"id": "M1", "text_ar": "خذوا عني", "chain_ids": [1, 2]}],
        "bundle": {"suggested_cl": "n:2"},
    }
    assert upsert_bundle(conn, payload) == "sample-bundle"
    payload["title_en"] = "Sample updated"
    assert upsert_bundles_batch(conn, [payload]) == 1
    row = conn.execute(
        "SELECT title_en, title_ar, chain_count, matn_count, suggested_cl_ar, payload_gz "
        "FROM bundles WHERE id = %s",
        ("sample-bundle",),
    ).fetchone()
    assert row is not None
    assert row[:5] == ("Sample updated", "خذوا عني", 2, 1, "الحسن")
    decoded = json.loads(gzip.decompress(bytes(row[5])).decode("utf-8"))
    assert decoded["title_en"] == "Sample updated"
