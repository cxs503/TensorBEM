#!/usr/bin/env python3
"""Independent reference-value audit for BEM-HULME-HEMISPHERE-DAMP (m32155).

Independence from the m32131 runner:
  * calls tensorbem.analytic.hulme_hemisphere_radiation directly (not via run.py);
  * primary config (n_terms=48, quad_order=128) must reproduce the six ref
    values hard-coded in case.json to 1e-8 (ref provenance check);
  * two *different* multipole configs (32/96 and 64/256) must converge to the
    same values (truncation/quadrature independence);
  * far-field energy identity (Haskind/Kochin): b33_ff = 12*pi*ka*|c0_heave|^2
    and b11_ff = 6*pi*ka^3*|c0_surge|^2 must equal the near-field damping to
    high accuracy (physics consistency of the reference itself);
  * values published in pre-m32131 in-repo docs (docs/bem_hulme_hemisphere_case.md,
    docs/case_bem_hulme_diff_verif_independent_limits.md) must agree to 5 dp.
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorbem.analytic import hulme_hemisphere_radiation  # noqa: E402

CASE = json.loads(
    (REPO / "benchmarks/BEM-HULME-HEMISPHERE-DAMP/case.json").read_text()
)
REF = {}
for r in CASE["ref"]:
    ka = float(r["locator"].split("ka=")[1].split(",")[0])
    key = "B11" if "surge" in r["locator"] else "B33"
    REF.setdefault(ka, {})[key] = r["value"]

# 5-dp values as published in pre-m32131 in-repo docs
DOC_5DP = {
    0.5: {"B11": 0.09867, "B33": 0.33906},
    1.0: {"B11": 0.35349, "B33": 0.24840},
    2.0: {"B11": 0.34241, "B33": 0.10307},
}
# values read from docs/bem_hulme_hemisphere_case.md (pre-m32131 mission m21549)

out = {"per_ka": {}, "checks": {}}
ok = True
for ka in (0.5, 1.0, 2.0):
    row = {}
    prim = hulme_hemisphere_radiation(ka, n_terms=48, quad_order=128)
    row["primary_48_128"] = {
        "B11": prim.surge_damping_dimless,
        "B33": prim.heave_damping_dimless,
    }
    # provenance: primary config must equal case.json ref values
    for q in ("B11", "B33"):
        d = abs(row["primary_48_128"][q] - REF[ka][q])
        row[f"abs_diff_case_{q}"] = d
        ok &= d < 1e-8
    # independent configs
    for nt, qo in ((32, 96), (64, 256)):
        r = hulme_hemisphere_radiation(ka, n_terms=nt, quad_order=qo)
        row[f"cfg_{nt}_{qo}"] = {
            "B11": r.surge_damping_dimless,
            "B33": r.heave_damping_dimless,
        }
    b11s = [row[c]["B11"] for c in ("primary_48_128", "cfg_32_96", "cfg_64_256")]
    b33s = [row[c]["B33"] for c in ("primary_48_128", "cfg_32_96", "cfg_64_256")]
    row["B11_spread"] = max(b11s) - min(b11s)
    row["B33_spread"] = max(b33s) - min(b33s)
    ok &= row["B11_spread"] < 1e-4 and row["B33_spread"] < 1e-3
    # far-field energy identity
    row["ff_identity_B11_rel"] = abs(
        prim.surge_far_field_damping_dimless - prim.surge_damping_dimless
    ) / abs(prim.surge_damping_dimless)
    row["ff_identity_B33_rel"] = abs(
        prim.heave_far_field_damping_dimless - prim.heave_damping_dimless
    ) / abs(prim.heave_damping_dimless)
    ok &= row["ff_identity_B11_rel"] < 1e-3 and row["ff_identity_B33_rel"] < 1e-3
    # pre-m32131 in-repo doc values (5 dp)
    for q in ("B11", "B33"):
        d = abs(row["primary_48_128"][q] - DOC_5DP[ka][q])
        row[f"abs_diff_doc5dp_{q}"] = d
        ok &= d < 5.1e-5
    out["per_ka"][f"ka={ka}"] = row

out["checks"] = {
    "ref_provenance_primary_vs_case_json": "PASS" if ok else "FAIL",
    "note": (
        "primary(48,128) vs case.json < 1e-8; 3-config spread; "
        "far-field identity < 0.1%; doc 5-dp agreement"
    ),
}
out["overall"] = "PASS" if ok else "FAIL"

dest = REPO / "docs/m32155/evidence/ref_independent_check.json"
dest.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2)[:2000])
print("OVERALL:", out["overall"])
sys.exit(0 if ok else 1)
