#!/bin/bash
# Submit report to TensorPlatform

API_BASE="http://127.0.0.1:8010/api/v1"
USER="eco_admin"
PASS="EcoTest!2026pass"

# Login
TOKEN=$(curl -s -X POST "$API_BASE/tensor/login" -H "Content-Type: application/json" -d "{\"user\": \"$USER\", \"pass\": \"$PASS\"}" | python3 -c "import sys, json; print(json.load(sys.stdin).get('token', ''))")

if [ -z "$TOKEN" ]; then
    echo "Login failed"
    exit 1
fi

echo "Token: $TOKEN"

# Submit report
curl -s -X POST "$API_BASE/tensor/reports" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d @/tmp/report.json
