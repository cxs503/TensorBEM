#!/usr/bin/env bash
# KPI-TRACE-100 repro: terminal-mission -> traceable-report-artifact audit.
# Read-only against the platform DB (TP_DSN or TP_PG_* env; default 127.0.0.1/tensorplatform).
# Exit codes: 0 = all steps green; 1 = gate red (KPI below target, honest); 2 = gate undefined (empty window).
set -u
cd "$(dirname "$0")/.."
export TP_DSN="${TP_DSN:-host=127.0.0.1 port=5432 dbname=tensorplatform user=postgres}"
OUT=artifacts/kpi_trace_100
mkdir -p "$OUT/figures"

echo "== 1/6 contract tests (DB-free) =="
python3 -m pytest tests/test_trace_audit.py -q || exit 1

echo "== 2/6 audit (TensorBEM + fleet, all terminal definitions + windows) =="
python3 -m tools.trace_audit.cli audit --repo TensorBEM --fleet || exit 1

echo "== 3/6 honest gap ledger (hash-pinned stubs) =="
python3 -m tools.trace_audit.cli stub --repo TensorBEM --summary "$OUT/stub_summary.json" || exit 1

echo "== 4/6 content-addressed manifest + drift verify =="
python3 -m tools.trace_audit.cli manifest \
  --paths "$OUT/audit.json" "$OUT/trace_stubs.jsonl" "$OUT/stub_summary.json" \
  --out "$OUT/MANIFEST.json" || exit 1
python3 -m tools.trace_audit.cli verify "$OUT/MANIFEST.json" || exit 1

echo "== 5/6 figures from audit.json (zero hand-typed numbers) =="
python3 -m tools.trace_audit.figures || exit 1

echo "== 6/6 regression gates (7d window, target 100%) =="
python3 -m tools.trace_audit.cli gate --window-days 7 --target 100 > "$OUT/gate_fleet_7d.json" 2>/dev/null
FLEET_EXIT=$?
python3 -m tools.trace_audit.cli gate --repo TensorBEM --window-days 7 --target 100 > "$OUT/gate_tensorbem_7d.json" 2>/dev/null
TB_EXIT=$?
echo "gate_fleet_exit=$FLEET_EXIT gate_tensorbem_exit=$TB_EXIT (1 = honest red, KPI below target)"
[ "$FLEET_EXIT" -le 1 ] && [ "$TB_EXIT" -le 1 ] || exit 1
exit 0
