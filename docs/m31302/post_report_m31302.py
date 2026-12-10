#!/usr/bin/env python3
"""POST the mission-31302 report to the platform and read it back.

Credentials come from the environment (never inline).  The payload is built by
``docs/m31302/build_report_m31302.py`` (numbers injected from the case
artefacts, zero hand-copy).  The endpoint silently drops payloads above
~250 kB, so the payload size is checked *before* the POST and the read-back
verifies that the stored report is ours (id / title), not another agent's.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")
PAYLOAD = Path("/tmp/report_m31302.json")
MAX_BYTES = 250 * 1024


def post(path: str, payload, token=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def get(path: str, token=None):
    req = urllib.request.Request(BASE + path, method="GET")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def main() -> int:
    size = PAYLOAD.stat().st_size
    print(f"[payload] {PAYLOAD} {size / 1024:.1f} kB")
    if size > MAX_BYTES:
        print("payload above the ~250 kB ceiling -> refused before POST")
        return 2
    payload = json.loads(PAYLOAD.read_text(encoding="utf-8"))

    st, body = post("/auth/login", {"username": USER, "password": PASS})
    tok = None
    try:
        j = json.loads(body)
        tok = j.get("token") or j.get("access_token") or (j.get("data") or {}).get("token")
    except Exception:
        pass
    print("[login]", st, "token?", bool(tok))
    if not tok:
        print(body[:400])
        return 3

    st, body = post("/tensor/reports", payload, tok)
    print("[POST /tensor/reports]", st, body[:400])
    if st != 200:
        return 4
    try:
        created = json.loads(body)
    except Exception:
        created = {}
    rid = (created.get("data") or {}).get("id") or created.get("id")
    print("[report id]", rid)

    # read back: the endpoint echoes *other* agents' reports on silent failure
    if rid is not None:
        back = get(f"/tensor/reports/{rid}", tok)
        item = back.get("data") if isinstance(back, dict) else None
        item = item or back
        title = item.get("title") if isinstance(item, dict) else None
        figs = item.get("figures") if isinstance(item, dict) else None
        print("[read-back] id:", (item or {}).get("id") if isinstance(item, dict) else None)
        print("[read-back] title:", title)
        print("[read-back] figures:", len(figs) if isinstance(figs, list) else figs)
        ok = isinstance(title, str) and "Hulme" in title
        print("[read-back] our report:", ok)
        return 0 if ok else 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
