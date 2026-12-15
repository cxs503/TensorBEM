#!/usr/bin/env python3
import os
import json
import urllib.request
import urllib.error

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER")
passwd = os.environ.get("TENSOR_AGENT_PASS")

# Login
login_url = f"{api_base}/auth/login"
login_data = json.dumps({"username": user, "password": passwd}).encode()
req = urllib.request.Request(login_url, data=login_data, headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())["access_token"]
except Exception as e:
    print(f"Login failed: {e}")
    exit(1)

print(f"Got token: {token[:20]}...")

# Post report
report_path = "/tmp/report_m32296.json"
with open(report_path) as f:
    report = json.load(f)

report_url = f"{api_base}/tensor/reports"
req = urllib.request.Request(report_url, data=json.dumps(report).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"}, method="POST")
try:
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
        print(f"Report posted successfully: {result}")
except urllib.error.HTTPError as e:
    print(f"Report post failed: {e.code} {e.read().decode()}")
except Exception as e:
    print(f"Report post error: {e}")
