"""Unit tests for apply_english row computation, SQL batching, and CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType

import psycopg
import pytest
from psycopg import sql

from icma.apply_english import (
    EnglishUpdateRow,
    apply_english,
    apply_english_updates,
    build_update_batch_query,
    compute_english_update,
)
from icma.cli import _parser


def test_compute_english_update_preserves_curated_title() -> None:
    row = ("ubada-khudhu-anni", 730, "Take from Me", "خُذُوا عَنِّي", "عبادة بن الصامت")
    updated = compute_english_update(
        row,
        group_titles_en={"730": "Auto-translated Title"},
        display_names_en={"عبادة بن الصامت": "ʿUbāda b. al-Ṣāmit"},
    )
    assert updated == (
        "ubada-khudhu-anni",
        "Take from Me",
        "ʿUbāda b. al-Ṣāmit",
        "take from me ubada b. al-samit خذوا عني عبادة بن الصامت ubada-khudhu-anni",
    )


def test_compute_english_update_fills_empty_curated_title() -> None:
    row = ("custom-empty", 730, "   ", "خُذُوا عَنِّي", None)
    updated = compute_english_update(
        row,
        group_titles_en={"730": "  Take from Me  "},
        display_names_en={},
    )
    assert updated == (
        "custom-empty",
        "Take from Me",
        None,
        "take from me خذوا عني custom-empty",
    )


def test_compute_english_update_updates_generated_slug_and_strips_cl_key() -> None:
    row = ("g-42", 42, "Old Auto Title", "إِنَّمَا الأَعْمَالُ", " الحسن البصري ")
    updated = compute_english_update(
        row,
        group_titles_en={"42": "Actions Are by Intentions"},
        display_names_en={"الحسن البصري": "al-Ḥasan al-Baṣrī"},
    )
    assert updated == (
        "g-42",
        "Actions Are by Intentions",
        "al-Ḥasan al-Baṣrī",
        "actions are by intentions al-hasan al-basri انما الاعمال الحسن البصري g-42",
    )

    # Missing group_id keeps existing title_en rather than blanking it.
    fallback = compute_english_update(
        ("g-99", 99, "Existing", "متن", "غير معروف"),
        group_titles_en={},
        display_names_en={},
    )
    assert fallback == ("g-99", "Existing", None, "existing متن غير معروف g-99")


def test_build_update_batch_query() -> None:
    query = build_update_batch_query(3).as_string(None)
    assert "UPDATE bundles AS b SET" in query
    assert "title_en = v.title_en" in query
    assert "suggested_cl_en = v.cl_en" in query
    assert "search_norm = v.search_norm" in query
    assert query.count("(%s::text, %s::text, %s::text, %s::text)") == 3
    assert ") AS v(id, title_en, cl_en, search_norm) WHERE b.id = v.id" in query

    with pytest.raises(ValueError, match="positive"):
        build_update_batch_query(0)


class _FakeResult:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[object, ...]]:
        return list(self._rows)


class _FakeCursor:
    def __init__(self, executed: list[tuple[str, list[object]]]) -> None:
        self._executed = executed

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: sql.Composed | str, params: list[object]) -> None:
        sql_text = query.as_string(None) if isinstance(query, sql.Composed) else query
        self._executed.append((sql_text, list(params)))


class _FakeConn:
    def __init__(self, select_rows: list[tuple[object, ...]] | None = None) -> None:
        self.select_rows = select_rows or []
        self.direct_sql: list[str] = []
        self.cursor_calls: list[tuple[str, list[object]]] = []

    def __enter__(self) -> _FakeConn:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: str) -> _FakeResult:
        self.direct_sql.append(query)
        return _FakeResult(self.select_rows)

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.cursor_calls)


def test_apply_english_updates_batches_and_flattens_params() -> None:
    conn = _FakeConn()
    updates: list[EnglishUpdateRow] = [
        (f"g-{i}", f"Title {i}", f"CL {i}" if i % 2 == 0 else None, f"title {i} g-{i}")
        for i in range(5)
    ]
    count = apply_english_updates(conn, updates, batch_size=2)  # type: ignore[arg-type]
    assert count == 5
    assert len(conn.cursor_calls) == 3
    assert [len(params) for _, params in conn.cursor_calls] == [8, 8, 4]
    assert conn.cursor_calls[0][1] == [
        "g-0",
        "Title 0",
        "CL 0",
        "title 0 g-0",
        "g-1",
        "Title 1",
        None,
        "title 1 g-1",
    ]
    assert conn.cursor_calls[2][1] == ["g-4", "Title 4", "CL 4", "title 4 g-4"]
    assert apply_english_updates(conn, []) == 0  # type: ignore[arg-type]


def test_apply_english_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "group_titles_en.json").write_text(
        json.dumps({"10": "Intentions", "20": "Ignored Curated"}),
        encoding="utf-8",
    )
    (tmp_path / "display_names_en.json").write_text(
        json.dumps({"الحسن": "al-Ḥasan", "عبادة": "ʿUbāda"}),
        encoding="utf-8",
    )

    fake_conn = _FakeConn(
        select_rows=[
            ("g-10", 10, "", "إنما الأعمال", "الحسن"),
            ("ubada-khudhu-anni", 20, "Curated Title", "خذوا عني", "عبادة"),
            ("g-30", 30, "", "متن آخر", None),
        ]
    )
    connect_kwargs: dict[str, object] = {}

    def _fake_connect(url: str, **kwargs: object) -> _FakeConn:
        connect_kwargs["url"] = url
        connect_kwargs.update(kwargs)
        return fake_conn

    monkeypatch.setattr(psycopg, "connect", _fake_connect)

    stats = apply_english(tmp_path, "postgres://example/icma", batch_size=2)
    assert connect_kwargs == {"url": "postgres://example/icma", "autocommit": True}
    assert stats == {"total": 3, "updated": 3, "titles_filled": 2, "cl_en_filled": 2}
    assert fake_conn.direct_sql == [
        "SELECT id, group_id, title_en, title_ar, suggested_cl_ar FROM bundles",
        "VACUUM (ANALYZE) bundles;",
    ]
    assert len(fake_conn.cursor_calls) == 2
    assert fake_conn.cursor_calls[0][1][:4] == [
        "g-10",
        "Intentions",
        "al-Ḥasan",
        "intentions al-hasan انما الاعمال الحسن g-10",
    ]
    assert fake_conn.cursor_calls[0][1][4:8] == [
        "ubada-khudhu-anni",
        "Curated Title",
        "ʿUbāda",
        "curated title ubada خذوا عني عبادة ubada-khudhu-anni",
    ]


def test_cli_parses_english_commands() -> None:
    parser = _parser()

    args = parser.parse_args(
        ["apply-english", "--corpus-en-dir", "../data/work/corpus_en", "--batch-size", "250"]
    )
    assert args.command == "apply-english"
    assert args.corpus_en_dir == Path("../data/work/corpus_en")
    assert args.batch_size == 250

    upload_args = parser.parse_args(
        [
            "upload-corpus",
            "--db",
            "hadith-kg.db",
            "--matns",
            "matns.jsonl.gz",
            "--titles-en",
            "group_titles_en.json",
            "--narrators-en",
            "narrators_en.json",
        ]
    )
    assert upload_args.command == "upload-corpus"
    assert upload_args.titles_en == Path("group_titles_en.json")
    assert upload_args.narrators_en == Path("narrators_en.json")
