#!/usr/bin/env python3
"""Publish the m29534 KPI-TRACE-100 rework4 report (login + POST, receipt printed)."""
import json
import os
import pathlib
import urllib.request

BASE = os.environ["TENSOR_API_BASE"]
payload = json.loads(pathlib.Path("/tmp/report_m29534.json").read_text(encoding="utf-8"))


def post(path, body, token=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


status, login = post("/auth/login", {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]})
token = login.get("access_token") or login.get("token") or (login.get("data") or {}).get("access_token")
print("login:", status, "token_len=", len(token or ""))
status, rep = post("/tensor/reports", payload, token)
print("report:", status, json.dumps(rep, ensure_ascii=False)[:400])
