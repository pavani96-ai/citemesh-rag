"""Tests for the guard that checks model-written SQL before it runs on PostgreSQL."""

import pytest

from app.exception_handling.exceptions import UnsafeQueryError
from app.rag.structured.sql_guard import guard

TABLES = {"t": "d_main", "items": "d_items"}
PARAMS = {"sku": "A1", "ids": [1, 2]}


ALLOWED_QUERIES_ARE_REWRITTEN_TO_STORED_TABLES_CASES = [
        ("SELECT SUM(amount) FROM t", 'SELECT SUM(amount) FROM ds."d_main" AS t'),
        (
            "SELECT t.x FROM t JOIN items i ON i.source_row = t.source_row",
            'SELECT t.x FROM ds."d_main" AS t JOIN ds."d_items" AS i '
            "ON i.source_row = t.source_row",
        ),
        (
            "WITH x AS (SELECT * FROM t) SELECT COUNT(*) FROM x",
            'WITH x AS (SELECT * FROM ds."d_main" AS t) SELECT COUNT(*) FROM x',
        ),
        (
            "SELECT a FROM t UNION SELECT a FROM items",
            'SELECT a FROM ds."d_main" AS t UNION SELECT a FROM ds."d_items" AS items',
        ),
        (
            "SELECT ticker FROM t ORDER BY buybacks DESC NULLS LAST LIMIT 1",
            'SELECT ticker FROM ds."d_main" AS t ORDER BY buybacks DESC NULLS LAST LIMIT 1',
        ),
        (
            "SELECT region, ROUND(AVG(amount), 2) FROM t GROUP BY region",
            'SELECT region, ROUND(CAST(AVG(amount) AS DECIMAL), 2) FROM ds."d_main" AS t '
            "GROUP BY region",
        ),
    ]


def test_allowed_queries_are_rewritten_to_stored_tables() -> None:
    """Listed short names become the stored ds tables; aliases and CTE names are kept."""
    for text, expected in ALLOWED_QUERIES_ARE_REWRITTEN_TO_STORED_TABLES_CASES:
        assert guard(text, TABLES, PARAMS).sql == expected


def test_parameters_become_psycopg_placeholders() -> None:
    """$name becomes %(name)s, each used name is reported once, and % signs are doubled."""
    guarded = guard(
        "SELECT * FROM t WHERE sku = $sku AND id = ANY($ids) AND note ILIKE '%x%' OR sku = $sku",
        TABLES, PARAMS,
    )
    assert "sku = %(sku)s" in guarded.sql and "ANY(%(ids)s)" in guarded.sql
    assert "'%%x%%'" in guarded.sql
    assert guarded.params == ("sku", "ids")


UNSAFE_QUERIES_ARE_REFUSED_CASES = [
        ("SELECT * FROM ds.d_other", "without a schema"),
        ("SELECT * FROM d_other", "Unknown table d_other"),
        ("SELECT * FROM pg_stat_activity", "Unknown table pg_stat_activity"),
        ("SELECT * FROM pg_catalog.pg_roles", "without a schema"),
        ("SELECT * FROM information_schema.tables", "without a schema"),
        ("SELECT query_to_xml('select * from ds.d_other', true, false, '')", "query_to_xml"),
        ("SELECT pg_sleep(10)", "pg_sleep"),
        ("SELECT set_config('role', 'rag_c_other', true)", "set_config"),
        ("SELECT current_setting('role')", "current_setting"),
        ("SELECT pg_read_file('/etc/passwd')", "pg_read_file"),
        ("SELECT * FROM dblink('host=x', 'select 1') AS r(a int)", "dblink"),
        ("SET ROLE rag_c_other", "SELECT statement only"), ("RESET ROLE", "SELECT statement only"),
        ("DELETE FROM t", "SELECT statement only"), ("SELECT * FROM t FOR UPDATE", "Row locks"),
        ("SELECT * INTO copy FROM t", "INTO is not allowed"),
        ("WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x", "DELETE is not allowed"),
        ("SELECT 1 FROM t; DROP TABLE t", "exactly one statement"),
        ("SELECT * FROM t WHERE sku = $other", r"Unknown parameter \$other"),
        ("WITH t AS (SELECT 1) SELECT * FROM t", "not a table"),
    ]


def test_unsafe_queries_are_refused() -> None:
    """Other tables, catalogs, unsafe functions, role changes, and writes are refused."""
    for text, reason in UNSAFE_QUERIES_ARE_REFUSED_CASES:
        with pytest.raises(UnsafeQueryError, match=reason):
            guard(text, TABLES, PARAMS)


def test_refusal_names_the_allowed_tables() -> None:
    """The refusal tells the model which tables it may use, so the retry can fix it."""
    with pytest.raises(UnsafeQueryError, match="Use only: items, t"):
        guard("SELECT * FROM orders", TABLES, PARAMS)


def test_a_with_name_does_not_unlock_a_real_table_of_that_name() -> None:
    """A WITH name counts only where PostgreSQL would read it, spelled as PostgreSQL reads it."""
    for text in (
        "WITH pg_roles AS (SELECT * FROM pg_roles) SELECT rolname FROM pg_roles",
        "SELECT (WITH pg_roles AS (SELECT 1) SELECT 1) FROM t, pg_roles",
        'WITH "PG_ROLES" AS (SELECT 1) SELECT * FROM pg_roles',
        "WITH a AS (SELECT * FROM b), b AS (SELECT 1) SELECT * FROM a",
    ):
        with pytest.raises(UnsafeQueryError, match="Unknown table"):
            guard(text, TABLES, PARAMS)


def test_a_with_query_can_read_the_ones_before_it() -> None:
    """Chained, nested, and recursive WITH queries over the listed tables still run."""
    for text in (
        "WITH a AS (SELECT * FROM t), b AS (SELECT * FROM a) SELECT * FROM b",
        "WITH a AS (SELECT * FROM t) SELECT * FROM items WHERE x IN (SELECT x FROM a)",
        "WITH RECURSIVE r AS (SELECT 1 AS n UNION SELECT n + 1 FROM r) SELECT n FROM r",
    ):
        assert guard(text, TABLES, PARAMS).sql


def test_a_cast_cannot_turn_numbers_into_names_from_the_catalog() -> None:
    """regrole, regclass, and the like print role and table names, so only value types cast."""
    for target in ("regrole", "regclass", "oid", '"regrole"', "pg_catalog.regrole", "name"):
        with pytest.raises(UnsafeQueryError, match="type"):
            guard(f"SELECT CAST(x AS {target}) FROM t", TABLES, PARAMS)
    for target in ("numeric(10,2)", "int", "bigint", "double precision", "text", "date",
                   "timestamp", "boolean", "money", "text[]"):
        assert guard(f"SELECT CAST(x AS {target}) FROM t", TABLES, PARAMS).sql
