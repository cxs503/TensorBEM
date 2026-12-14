import requests
import json

url = "http://127.0.0.1:8010/api/v1/tensor/reports"
headers = {"Authorization": "Bearer dummy", "Content-Type": "application/json"}
data = {"title": "test", "summary": "test"}
resp = requests.post(url, headers=headers, json=data)
print("Report Response:", resp.text)
