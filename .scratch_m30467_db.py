#!/usr/bin/env python3
import json, os, subprocess

# Query the research plan for the topic from the DB (read-only).
sql = r"""
SELECT table_name FROM information_schema.tables
WHERE table_schema='public' AND table_name ILIKE '%plan%' OR table_name ILIKE '%research%' OR table_name ILIKE '%topic%' OR table_name ILIKE '%paper%'
ORDER BY table_name;
"""
out = subprocess.run(["psql", "-d", os.environ.get("TP_PG_DB","tensorplatform"), "-tA", "-c", sql],
                     capture_output=True, text=True)
print("TABLES:\n", out.stdout, out.stderr[:500])
