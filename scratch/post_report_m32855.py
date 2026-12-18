#!/usr/bin/env python3
"""Login and POST the m32855 report."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

body = json.dumps({"username": user, "password": pw}).encode()
req = urllib.request.Request(base + "/auth/login", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    raw = json.loads(resp.read()); token = raw.get("access_token") or raw.get("token")
print("login ok")

payload = open("/tmp/report_m32855.json", "rb").read()
req = urllib.request.Request(base + "/tensor/reports", data=payload,
                             headers={"Authorization": "Bearer " + token,
                                      "Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    out = json.loads(resp.read())
print("POST status:", resp.status)
print(json.dumps(out)[:500])
