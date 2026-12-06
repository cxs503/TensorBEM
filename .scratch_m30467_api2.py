#!/usr/bin/env python3
import json, os, urllib.request

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(r, timeout=30) as resp:
        return json.loads(resp.read().decode())

login = req("POST", "/auth/login", {"username": USER, "password": PASS})
token = login.get("access_token") or login.get("token")

for path in ["/tensor/papers/tensorbem-wave-ice-benchmarks",
             "/tensor/papers",
             "/tensor/research_plans",
             "/tensor/topics",
             "/tensor/reports?mission_id=30392",
             "/tensor/reports?topic=tensorbem-wave-ice-benchmarks"]:
    try:
        d = req("GET", path, token=token)
        s = json.dumps(d, ensure_ascii=False)
        print(f"=== {path} (len {len(s)}) ===")
        print(s[:2500])
    except Exception as e:
        print(f"--- {path} failed: {e}")
