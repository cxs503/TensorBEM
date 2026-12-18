#!/usr/bin/env python3
"""Publish the R1 independent-audit report for mission 32792."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _post(url: str, payload: dict, token: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    login = _post(f"{base}/auth/login", {
        "username": os.environ["TENSOR_AGENT_USER"],
        "password": os.environ["TENSOR_AGENT_PASS"],
    })
    token = login.get("access_token") or login.get("token") or login.get("data", {}).get("access_token")
    if not token:
        raise SystemExit(f"login failed: {login}")
    report = json.loads(Path("/tmp/report.json").read_text())
    out = _post(f"{base}/tensor/reports", report, token)
    print(json.dumps(out, ensure_ascii=False)[:500])


if __name__ == "__main__":
    main()
