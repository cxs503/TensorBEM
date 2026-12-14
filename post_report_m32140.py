#!/usr/bin/env python3
"""Post the m32140 R1 independent-review report (BEM-CRACK-SIF-MULTI-GEOMETRY)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

# --- login ---
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    login = json.load(r)
token = login.get("access_token") or login.get("token")
if not token:
    raise SystemExit(f"no token in login response: {list(login)}")
print("login ok, token len", len(token))

# --- report ---
report = json.load(open("/tmp/report_m32140.json"))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    resp = json.load(r)
print("reportPOST ok:", json.dumps(resp)[:300])
