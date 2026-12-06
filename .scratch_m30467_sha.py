#!/usr/bin/env python3
"""Add sha256 block to acoustic_cyl_attribution.json (T1 convention)."""
import hashlib, json
from pathlib import Path

HERE = Path("papers/tensorbem-wave-ice-benchmarks")
DATA = HERE / "data"
CELL = DATA / "cells"
FINAL = DATA / "acoustic_cyl_attribution.json"
RUN = HERE / "run_acoustic_cyl_attribution.py"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# combined hash of all 18 per-cell raw files (sorted by name for determinism)
cell_files = sorted(CELL.glob("*.json"))
combined = b""
for f in cell_files:
    combined += f.read_bytes()
cells_combined = hashlib.sha256(combined).hexdigest()

d = json.loads(FINAL.read_text())
d["sha256"] = {
    "run_attribution": sha(RUN),
    "n_cell_files": len(cell_files),
    "cells_combined": cells_combined,
    "note": ("cells_combined = sha256 of the concatenation of the 18 per-cell raw "
             "JSON files (data/cells/ka<ka>_p<panels>_<config>.json, sorted by name); "
             "attribution_json = sha256 of the file content with the sha256."
             "attribution_json field blanked to the empty string"),
}
# self-hash: blank the self field, hash, restore
d["sha256"]["attribution_json"] = ""
blob = json.dumps(d, indent=2, default=str) + "\n"
d["sha256"]["attribution_json"] = hashlib.sha256(blob.encode()).hexdigest()
FINAL.write_text(json.dumps(d, indent=2, default=str) + "\n")
print("cell files:", len(cell_files))
print("run_attribution:", d["sha256"]["run_attribution"])
print("cells_combined:", d["sha256"]["cells_combined"])
print("attribution_json:", d["sha256"]["attribution_json"])
