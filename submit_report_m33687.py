#!/usr/bin/env python3
import json
import urllib.request
import os

TENSOR_API_BASE = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
TENSOR_AGENT_USER = os.environ.get('TENSOR_AGENT_USER', 'eco_admin')
TENSOR_AGENT_PASS = os.environ.get('TENSOR_AGENT_PASS', 'EcoTest!2026pass')

# Login
login_url = f"{TENSOR_API_BASE}/auth/login"
login_data = json.dumps({"username": TENSOR_AGENT_USER, "password": TENSOR_AGENT_PASS}).encode()
req = urllib.request.Request(login_url, data=login_data, headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(req) as resp:
        login_resp = json.loads(resp.read())
        print(f"Login response: {login_resp}")
        # Try different keys for token
        token = login_resp.get('token') or login_resp.get('access_token') or login_resp.get('jwt')
        if not token:
            print("No token found in login response")
            exit(1)
        print(f"TOKEN={token}")
        
        # Submit report
        report_url = f"{TENSOR_API_BASE}/tensor/reports"
        with open('report_m33687.json', 'r') as f:
            report_data = json.load(f)
        
        report_req = urllib.request.Request(report_url, data=json.dumps(report_data).encode(), headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {token}'})
        with urllib.request.urlopen(report_req) as resp:
            report_resp = json.loads(resp.read())
            print(f"Report submitted: {report_resp}")
except Exception as e:
    print(f"Error: {e}")
