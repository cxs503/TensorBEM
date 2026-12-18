#!/usr/bin/env python3
import json
import urllib.request
import urllib.error
import os

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

def request(path, payload=None, token=None, method=None):
    url = f"{BASE}{path}"
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"))
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()[:400]
    except Exception as exc:
        return -1, repr(exc)

def login():
    for path in ("/auth/login", "/api/v1/auth/login", "/tensor/login", "/login"):
        status, body = request(path, {"username": USER, "password": PASS})
        if status == 200:
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                continue
            token = data.get("access_token") or data.get("token") or (data.get("data") or {}).get("access_token")
            if token:
                print("login ok via", path)
                return token
        print("login", path, status, body[:120])
    return None

# Load report
with open("report_final.json") as f:
    report = json.load(f)

token = login()
if not token:
    print("no token; cannot publish")
    raise SystemExit(1)

status, response = request("/tensor/reports", report, token=token)
print("POST /tensor/reports ->", status, response[:500])
