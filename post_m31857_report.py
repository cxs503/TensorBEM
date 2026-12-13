#!/usr/bin/env python3
import json, os, pathlib, urllib.request, urllib.error
BASE = os.environ["TENSOR_API_BASE"]

def req(method, path, payload=None, token=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400].decode(errors="replace")

st, body = req("POST", "/login", {"username": os.environ["TENSOR_AGENT_USER"],
                                  "password": os.environ["TENSOR_AGENT_PASS"]})
tok = body.get("access_token", "")
payload = json.loads(pathlib.Path("/root/tp-agent/work/m31857/_report_m31857.json").read_text())
st, resp = req("POST", "/tensor/reports", payload, token=tok)
print("POST /tensor/reports ->", st)
print(json.dumps(resp, ensure_ascii=False)[:500])
