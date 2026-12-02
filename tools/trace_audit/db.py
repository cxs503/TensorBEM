"""Read-only PostgreSQL adapter for the KPI-TRACE-100 audit.

The audit must never be able to mutate platform state, so the session is opened
with ``default_transaction_read_only = on`` before the first query; the DSN is
taken from ``TP_DSN`` (or the discrete ``TP_PG_*`` variables) and never logged.
"""
from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_DSN = "host=127.0.0.1 port=5432 dbname=tensorplatform"

MISSION_SQL = """
SELECT id, repo, status, fail_stage, finished_at, result, created_at, report_id
FROM tensor_dev_missions
WHERE repo = %(repo)s OR %(repo)s IS NULL
"""

REPORT_SQL = """
SELECT id, mission_id, status, title, markdown IS NOT NULL AND length(markdown) > 0 AS has_markdown,
       figures, created_at
FROM tensor_reports
WHERE mission_id IS NOT NULL
"""


def dsn() -> str:
    explicit = os.environ.get("TP_DSN")
    if explicit:
        return explicit
    user = os.environ.get("TP_PG_USER", "foundation")
    password = os.environ.get("TP_PG_PASSWORD", "")
    dbname = os.environ.get("TP_PG_DB", "tensorplatform")
    host = os.environ.get("TP_PG_HOST", "127.0.0.1")
    port = os.environ.get("TP_PG_PORT", "5432")
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def connect(*, readonly: bool = True):
    import psycopg  # local import: the package stays importable without a DB

    conn = psycopg.connect(dsn(), connect_timeout=10)
    if readonly:
        conn.read_only = True
    return conn


def _jsonable(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def fetch_missions(conn, repo: str | None = None) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(MISSION_SQL, {"repo": repo})
        cols = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            rec = dict(zip(cols, row))
            rec["result"] = _jsonable(rec.get("result"))
            out.append(rec)
        return out


def fetch_reports(conn) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(REPORT_SQL)
        cols = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            rec = dict(zip(cols, row))
            rec["figures"] = _jsonable(rec.get("figures"))
            out.append(rec)
        return out