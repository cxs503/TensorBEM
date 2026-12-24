#!/usr/bin/env python3
"""Login and publish the m35019 report."""
import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

# Login
req = urllib.request.Request(
    f"{base}/tensor/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    token = json.load(resp).get("token", "")
print(f"token_len={len(token)}")

# Publish report
report = json.loads(open("/tmp/report.json").read())
req = urllib.request.Request(
    f"{base}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    d = json.load(resp)
    print("report_id:", d.get("id", d))
