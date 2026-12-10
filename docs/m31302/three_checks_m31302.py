#!/usr/bin/env python3
"""开工三查 (mission 31302, keywords=TensorBEM) — reproducible record.

Three checks, three channels, all read-only:

1. ``knowledge_base`` 同域 capability  -> ``GET /tensor/knowledge/search`` (engine at
   :8021) **and** the platform capability ledger (``/tensor/capabilities``).
2. ``negative_knowledge_ledger``      -> ``GET /tensor/negative-knowledge/search`` and
   the PostgreSQL table behind it.
3. ``oss_solutions``                  -> the PostgreSQL table ``oss_solutions``.

The raw answers are stored verbatim in ``docs/m31302/three_checks_m31302.json``
so that the report can quote them without hand-copying.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")
PG = os.environ.get("TP_PG_URL", "postgresql://postgres@127.0.0.1:5432/tensorplatform")
OUT = Path("/root/tp-agent/work/m31302/docs/m31302/three_checks_m31302.json")


def _req(path: str, method: str = "GET", body=None, token: str | None = None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
    )
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def psql(sql: str) -> str:
    p = subprocess.run(["psql", PG, "-At", "-F", " | ", "-c", sql],
                       capture_output=True, text=True, timeout=120)
    return p.stdout.strip()


def main() -> int:
    out: dict = {"mission_id": 31302, "keywords": "TensorBEM"}

    token = None
    for path in ("/auth/login", "/tensor/auth/login"):
        try:
            r = _req(path, "POST", {"username": USER, "password": PASS})
            token = r.get("token") or r.get("access_token") or (r.get("data") or {}).get("token")
            if token:
                out["login_endpoint"] = path
                break
        except Exception:
            continue

    # 1) knowledge_base ---------------------------------------------------
    kb = {}
    for q in ("TensorBEM", "Hulme hemisphere radiation"):
        try:
            kb[q] = _req(f"/tensor/knowledge/search?q={urllib.parse.quote(q)}&limit=20", token=token)
        except Exception as exc:
            kb[q] = {"error": str(exc)}
    out["knowledge_base_search"] = kb

    caps = {}
    try:
        items = _req("/tensor/capabilities?limit=1000", token=token)["items"]
        repos: dict = {}
        for c in items:
            repos[c.get("repo")] = repos.get(c.get("repo"), 0) + 1
        caps = {"total": len(items), "by_repo": repos,
                "TensorBEM_rows": sum(1 for c in items if c.get("repo") == "TensorBEM")}
    except Exception as exc:
        caps = {"error": str(exc)}
    out["capability_ledger"] = caps

    # 2) negative_knowledge_ledger ----------------------------------------
    nk = {}
    for q in ("Hulme", "TensorBEM"):
        try:
            nk[q] = _req(f"/tensor/negative-knowledge/search?q={urllib.parse.quote(q)}", token=token)
        except Exception as exc:
            nk[q] = {"error": str(exc)}
    out["negative_knowledge_search"] = nk
    out["negative_knowledge_rows_same_anchor"] = psql(
        "select entry_id||' | '||coalesce(failure_reason,'') from negative_knowledge_ledger "
        "where title ilike '%HULME-HEMISPHERE%' order by id desc limit 12"
    ).splitlines()

    # 3) oss_solutions ----------------------------------------------------
    out["oss_solutions_rows"] = psql(
        "select id||' | '||repo||' | '||feature_slug||' | '||tag from oss_solutions "
        "where feature_slug ilike '%HULME%' or repo ilike '%BEM%' order by id desc limit 12"
    ).splitlines()
    out["oss_solutions_detail_437"] = psql(
        "select method||E'\\nCONVENTIONS: '||conventions||E'\\nTRANSFER: '||transfer "
        "from oss_solutions where id=437"
    )
    out["feature_ledger_hulme"] = psql(
        "select slug||' | '||domain||' | '||source from feature_ledger "
        "where slug ilike '%hulme%' or title ilike '%hulme%' order by slug"
    ).splitlines()
    out["feature_ledger_total_rows"] = psql("select count(*) from feature_ledger")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "knowledge_base_search"},
                     ensure_ascii=False, indent=1)[:3000])
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    import urllib.parse  # noqa: E402  (used above)

    raise SystemExit(main())
