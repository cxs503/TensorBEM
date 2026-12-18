#!/usr/bin/env python3
"""Post report for m32938."""
import json
import urllib.request

url = "http://127.0.0.1:8010/api/v1/auth/login"
data = json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode('utf-8')
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    token = json.loads(resp.read())['access_token']

headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

with open('/tmp/report_m32938.json', 'rb') as f:
    report_data = f.read()

req2 = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/tensor/reports",
    data=report_data,
    headers=headers,
    method="POST"
)
with urllib.request.urlopen(req2) as resp:
    result = resp.read().decode('utf-8')
    print(f"Status: {resp.status}")
    print(f"Response: {result[:500]}")
