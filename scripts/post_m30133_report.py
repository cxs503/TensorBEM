#!/usr/bin/env python3
"""Post the m30133 report to the platform (urllib, no shell curl)."""
import json
import os
import sys
import urllib.request
from pathlib import Path

payload = json.loads(Path("/tmp/report_m30133.json").read_text())
api = os.environ["TENSOR_API_BASE"].rstrip("/")
creds = json.dumps({
    "username": os.environ["TENSOR_AGENT_USER"],
    "password": os.environ["TENSOR_AGENT_PASS"],
}).encode()
req = urllib.request.Request(api + "/auth/login", data=creds,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=60) as response:
    token = json.loads(response.read())["access_token"]
req = urllib.request.Request(
    api + "/tensor/reports", data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": f"Bearer {token}"},
)
with urllib.request.urlopen(req, timeout=120) as response:
    body = json.loads(response.read())
print(json.dumps(body)[:600])
print("report id:", body.get("id"))
