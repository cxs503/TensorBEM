#!/usr/bin/env python3
"""Login + post the m30639 report (report payload: /tmp/report_m30639.json)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    login = json.load(r)
token = login.get("access_token") or login.get("token")
if not token:
    raise SystemExit(f"no token in login response: {list(login)}")

report = json.loads(open("/tmp/report_m30639.json").read())
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    body = r.read().decode()
    print("status:", r.status)
    print(body[:500])
