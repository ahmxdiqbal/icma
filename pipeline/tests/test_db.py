"""Unit tests for bundle_row_params and Postgres integration tests.

Set ICMA_TEST_DATABASE_URL to run the integration tests against a real Postgres instance.
"""

import gzip
import json
import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from icma.db import bundle_row_params, migrate, upsert_bundle, upsert_bundles_batch

ADMIN_URL = os.environ.get("ICMA_TEST_DATABASE_URL")
requires_pg = pytest.mark.skipif(ADMIN_URL is None, reason="ICMA_TEST_DATABASE_URL not set")


def _sample_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": 1,
        "id": "sample-bundle",
        "title_en": "Sample",
        "title_ar": "خُذُوا عَنِّي",
        "generated_at": "2026-12-20T00:00:00+00:00",
        "source": {"selection": {"group_id": 730, "anchor_narrator_ids": [1]}},
        "books": [{}],
        "narrators": [{"id": 2, "display_name_ar": "الحسن البصري"}],
        "hadiths": [{}],
        "chains": [{}, {}],
        "matns": [{"id": "M1", "text_ar": "خذوا عني", "chain_ids": [1, 2]}],
        "bundle": {"suggested_cl": "n:2"},
    }
    payload.update(overrides)
    return payload


def test_bundle_row_params_with_narrators_en() -> None:
    payload = _sample_payload()
    row = bundle_row_params(payload, narrators_en={2: "al-Ḥasan al-Baṣrī"})
    assert len(row) == 14
    assert row[0] == "sample-bundle"
    assert row[1] == "Sample"
    assert row[2] == "خُذُوا عَنِّي"
    assert row[3] == 730
    assert row[4:9] == (1, 1, 2, 1, 1)
    assert row[9] == "الحسن البصري"
    assert row[10] == "al-Ḥasan al-Baṣrī"
    assert row[11] == "sample al-hasan al-basri خذوا عني الحسن البصري sample-bundle"
    assert row[12] == "2026-12-20T00:00:00+00:00"
    decoded = json.loads(gzip.decompress(row[-1]).decode("utf-8"))
    assert decoded["id"] == "sample-bundle"


def test_bundle_row_params_uses_payload_suggested_cl_en_when_map_is_none() -> None:
    payload = _sample_payload(suggested_cl_en="ʿUbāda b. al-Ṣāmit")
    row = bundle_row_params(payload)
    assert row[10] == "ʿUbāda b. al-Ṣāmit"
    assert "ubada b. al-samit" in row[11]

    no_cl_en = bundle_row_params(_sample_payload())
    assert no_cl_en[10] is None


def test_bundle_row_params_handles_missing_or_malformed_suggested_cl() -> None:
    for cl_value in (None, "gap:1", "n:not-an-int"):
        payload = _sample_payload(bundle={"suggested_cl": cl_value})
        row = bundle_row_params(payload, narrators_en={2: "al-Ḥasan al-Baṣrī"})
        assert row[9] is None
        assert row[10] is None
        assert row[11] == "sample خذوا عني sample-bundle"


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


@requires_pg
def test_migrate_is_idempotent(conn: psycopg.Connection) -> None:
    assert migrate(conn) == []
    names = [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY name")]
    assert "0005_bundles.sql" in names
    assert "0006_bundles_english.sql" in names


@requires_pg
def test_upsert_bundle_inserts_and_updates(conn: psycopg.Connection) -> None:
    payload = _sample_payload()
    assert upsert_bundle(conn, payload, narrators_en={2: "al-Ḥasan al-Baṣrī"}) == "sample-bundle"
    payload["title_en"] = "Sample updated"
    assert upsert_bundles_batch(conn, [payload], narrators_en={2: "al-Ḥasan al-Baṣrī"}) == 1
    row = conn.execute(
        "SELECT title_en, title_ar, chain_count, matn_count, suggested_cl_ar, "
        "suggested_cl_en, search_norm, payload_gz "
        "FROM bundles WHERE id = %s",
        ("sample-bundle",),
    ).fetchone()
    assert row is not None
    assert row[:7] == (
        "Sample updated",
        "خُذُوا عَنِّي",
        2,
        1,
        "الحسن البصري",
        "al-Ḥasan al-Baṣrī",
        "sample updated al-hasan al-basri خذوا عني الحسن البصري sample-bundle",
    )
    decoded = json.loads(gzip.decompress(bytes(row[7])).decode("utf-8"))
    assert decoded["title_en"] == "Sample updated"
