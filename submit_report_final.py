import requests
import json

# Login
login_url = "http://127.0.0.1:8010/api/v1/auth/login"
login_data = {"username": "eco_admin", "password": "EcoTest!2026pass"}
login_resp = requests.post(login_url, json=login_data)
token = login_resp.json()['access_token']

# Submit Report
report_url = "http://127.0.0.1:8010/api/v1/tensor/reports"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

with open("/root/tp-agent/work/m32221/docs/report.json", "r") as f:
    report_data = json.load(f)

# Fix the base64 fields
conv_b64 = open("/tmp/fig_conv_b64.txt").read()
pres_b64 = open("/tmp/fig_pres_b64.txt").read()

for fig in report_data['figures']:
    if fig['name'] == 'fig_convergence.png':
        fig['png_base64'] = conv_b64
    elif fig['name'] == 'fig_pressure_profile.png':
        fig['png_base64'] = pres_b64

resp = requests.post(report_url, headers=headers, json=report_data)
print(f"Status: {resp.status_code}")
print(resp.text)
