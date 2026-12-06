#!/usr/bin/env python3
"""Login and post the m30402 report (credentials from env, never on cmdline)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

login = json.dumps({"username": user, "password": pw}).encode()
req = urllib.request.Request(
    base + "/auth/login", data=login, headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req, timeout=30) as resp:
    body = json.load(resp)
token = body.get("token") or body.get("access_token")
if not token:
    raise SystemExit(f"no token in login response: {list(body)}")

payload = open("/tmp/report.json", "rb").read()
req = urllib.request.Request(
    base + "/tensor/reports",
    data=payload,
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
)
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = resp.read().decode()
        print("HTTP", resp.status)
        print(out[:600])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:600])
    raise SystemExit(1)
