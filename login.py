#!/usr/bin/env python3
import json
import urllib.request
import urllib.error

url = "http://127.0.0.1:8010/api/v1/tensor/login"
data = json.dumps({"username": "eco_admin", "password": "EcoTest!2026pass"}).encode('utf-8')
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())['token']
        print(token)
except urllib.error.HTTPError as e:
    print(f"Error: {e.code} {e.read()}")
