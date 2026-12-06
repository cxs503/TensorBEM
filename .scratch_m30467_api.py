#!/usr/bin/env python3
"""Fetch mission 30467 + research plan for topic tensorbem-wave-ice-benchmarks."""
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
print("login ok, token len", len(token or ""))

m = req("GET", "/tensor/missions/30467", token=token)
print("=== MISSION 30467 ===")
print(json.dumps(m, ensure_ascii=False, indent=1)[:4000])

# research plan for the topic
for path in ["/tensor/topics/tensorbem-wave-ice-benchmarks/research_plan",
             "/tensor/research_plans/tensorbem-wave-ice-benchmarks",
             "/tensor/topics/tensorbem-wave-ice-benchmarks"]:
    try:
        d = req("GET", path, token=token)
        print(f"=== {path} ===")
        print(json.dumps(d, ensure_ascii=False, indent=1)[:6000])
        break
    except Exception as e:
        print(f"--- {path} failed: {e}")
