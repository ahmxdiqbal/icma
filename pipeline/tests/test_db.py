"""Integration tests against a real Postgres. Set ICMA_TEST_DATABASE_URL to run them."""

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from icma.db import migrate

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
    assert len(names) >= 1
