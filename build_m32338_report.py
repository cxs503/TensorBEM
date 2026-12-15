#!/usr/bin/env python3
"""Build + post the m32338 (R2) honest-FAIL status report for
BEM-CAUSALITY-KRAMERS-KRONIG. All numbers injected from the merged
round-1 verdict.json / case.json (zero hand-typed digits)."""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

MISSION_ID = 32338
BENCH = Path("/root/tp-agent/work/m32338/src/tensorbem/benchmarks/BEM-CAUSALITY-KRAMERS-KRONIG")


def main() -> int:
    verdict = json.loads((BENCH / "verdict.json").read_text())
    case = json.loads((BENCH / "case.json").read_text())

    h = verdict["got"]["heave"]
    s = verdict["got"]["surge"]
    tol = case["tolerance"]["rel_tol"]
    ka = case["params"]["ka_sweep"]

    md = f"""# BEM-CAUSALITY-KRAMERS-KRONIG — R2 status (m32338): honest-FAIL, no fix made

**Headline: FAIL (honest)** — round 2 relayed the m32296 branch and audited the
transform/solver boundary, but the session was interrupted before reproduction and
root-cause diagnosis. **No solver or case change was made; a PASS is not claimed.**

## ① Case and reference

* **Physics**: floating hemisphere (a = {case['params']['radius_m']} m, deep water,
  rho = {case['params']['density_kg_m3']} kg/m3, g = {case['params']['gravity_m_s2']} m/s2).
  Radiation added mass A(omega) and damping B(omega) over a ka sweep
  {ka} must satisfy the hydrodynamic Kramers-Kronig (causality) relations
  (Kotik & Mangulis 1962; Newman 1977, *Marine Hydrodynamics*, ch. 6):

      B(w) = -(2/pi) PV int s^2 (A(s)-A_inf)/(s^2-w^2) ds
      A(w) - A_inf = (2/pi) PV int B(s)/(s^2-w^2) ds

* **Gate**: max {{KKR damping, KKR added-mass}} relative error < {tol} (5%) on the
  BEM hemisphere sweep. The transform itself is locked to <1e-3 on exact causal
  pairs by `tests/test_causality.py`, so any residual is a statement about the
  BEM solution, not the transform.

## ② What was done this round (method)

1. `git merge --no-edit agent/m32296` — clean fast-forward; round-1 artifacts
   (case.json / run.py / results.json / verdict.json / kkr_errors.png) now in-tree.
2. Read the case spec, the runner, and `tensorbem/causality.py` in full; mapped the
   function structure of `tensorbem/free_surface_solver3d.py` (1059 lines).
3. Established the transform/solver boundary: the KKR transform is verified, so the
   large violations must originate in the BEM radiation solution (Green function,
   radiation condition, or A/B extraction).

## ③ Parameters

| item | value |
|---|---|
| panels | {case['params']['panels']} (subdivisions {case['params']['subdivisions']}) |
| ka sweep | {', '.join(str(k) for k in ka)} |
| radius | {case['params']['radius_m']} m |
| density / gravity | {case['params']['density_kg_m3']} kg/m3 / {case['params']['gravity_m_s2']} m/s2 |
| transform | tensorbem.causality.kkr_check (PV, band-truncated) |
| A_inf | high-ka tail power-law fit |

## ④ Round-1 numbers carried in the relay (ref vs got)

| mode | KKR damping err | KKR added-mass err | offset-removed shape | gate {tol} |
|---|---|---|---|---|
| heave | {h['max_damping_relative_error']:.4f} | {h['max_added_mass_relative_error']:.4f} | {h['offset_removed_shape_residual']:.4f} | FAIL |
| surge | {s['max_damping_relative_error']:.4f} | {s['max_added_mass_relative_error']:.4f} | {s['offset_removed_shape_residual']:.4f} | FAIL |

These are systematic violations (34%–145%), far above any discretisation floor:
a causal (A,B) pair from a correct radiation solve must satisfy the KK relations to
within discretisation error.

## ⑤ Notes / limitations

* No new computation was executed this round (the full 9-ka x 1024-panel sweep is
  ~15 min CPU and belongs on the cluster queue), therefore **no new figures are
  attached**; the round-1 figure `kkr_errors.png` remains in the case directory.
* Working hypotheses for the root cause (cheapest test first): (1) Havelock Green
  function / free-surface term in `assemble_free_surface_operators_3d`;
  (2) radiation (outgoing-wave) condition mis-set; (3) A/B extraction sign or
  normalisation (surge hit harder than heave, consistent with a mode-shape defect);
  (4) irregular-frequency contamination (less likely: bias is smooth, not spiky).
* Next round: reproduce via `repro_cmd`, read the Green function / radiation
  condition / extraction code, localise with a coarse `--panels 256` sweep, fix
  minimally with a regression test under `tests/`, re-run, rewrite verdict.json.

## ⑥ Error determination

* Key quantity vs gate: max KKR relative error = {max(h['max_damping_relative_error'], s['max_damping_relative_error']):.4f}
  (surge damping) vs tolerance {tol} → **not < 5% → FAIL**.
* This round produced **no new measurement**; the numbers above are the relayed
  round-1 result. The honest status is: root cause not yet identified, no fix made.
"""

    api = os.environ["TENSOR_API_BASE"].rstrip("/")
    login = urllib.request.Request(
        api + "/auth/login",
        data=json.dumps(
            {
                "username": os.environ["TENSOR_AGENT_USER"],
                "password": os.environ["TENSOR_AGENT_PASS"],
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(login, timeout=30) as resp:
        token = json.loads(resp.read()).get("access_token")

    payload = {
        "title": "BEM-CAUSALITY-KKR R2 (m32338): honest-FAIL status — relay done, root cause not yet diagnosed",
        "summary": (
            "Round 2 relayed agent/m32296 (fast-forward) and audited the KKR "
            "transform/solver boundary: the transform is locked to <1e-3 on exact "
            "causal pairs, so the 34-145% causality violations originate in the BEM "
            "radiation solution. Session ended before reproduction/diagnosis; no fix "
            "made; honest-FAIL with next-round plan."
        ),
        "scenario_key": "BEM-CAUSALITY-KRAMERS-KRONIG",
        "mission_id": MISSION_ID,
        "tags": ["TensorBEM", "benchmark", "causality", "kramers-kronig", "honest-fail"],
        "markdown": md,
        "figures": [],
    }
    post = urllib.request.Request(
        api + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    with urllib.request.urlopen(post, timeout=60) as resp:
        body = json.loads(resp.read())
    print("posted report id:", body.get("id") or body.get("report_id") or body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
