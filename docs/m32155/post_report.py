"""Post the m32155 audit report to the platform (token from env, payload /tmp/report.json)."""
import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                    "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
tok = json.load(urllib.request.urlopen(req)).get("access_token", "")
print("token_len", len(tok))
rep = open("/tmp/report.json", "rb").read()
req2 = urllib.request.Request(
    base + "/tensor/reports", data=rep,
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + tok}, method="POST")
resp = urllib.request.urlopen(req2)
print("status", resp.status)
print(resp.read()[:300].decode())
