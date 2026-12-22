#!/usr/bin/env python3
"""Sensitivity of the two-cylinder BEM loads to vertical grading and draft.

Both variants are evaluated on the coarse 24x4 mesh (432 panels) where a single
solve takes ~45 s, so the study stays inside a short cluster job:

* ``grading``: vertical ring clustering exponent (2.0, 2.5, 3.0) -- rings are
  placed at ``z_j = -draft * (j/n_levels)**grading``, clustered towards the free
  surface where the wave potential lives;
* ``draft_factor``: draft / radius (12, 16, 24) -- the deep-water assumption
  needs ``exp(-2 k draft) -> 0``; at ``ka = 1`` and draft 16 this is 1.5e-14.

Output: ``sensitivity.json`` next to this script.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from reference import multiple_scattering_solution  # noqa: E402
from run import bem_pair_forces, compare, _json_complex  # noqa: E402

KA = 1.0
D_OVER_A = 3.0
RADIUS = 1.0
AMPLITUDE = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
N_THETA = 24
N_LEVELS = 4


def _run(**kwargs) -> dict:
    entry = bem_pair_forces(
        KA, D_OVER_A,
        radius=RADIUS, amplitude=AMPLITUDE, density=DENSITY, gravity=GRAVITY,
        draft_factor=kwargs.get("draft_factor", 16.0),
        grading=kwargs.get("grading", 2.5),
        n_theta=N_THETA, n_levels=N_LEVELS,
    )
    return entry


def main() -> None:
    sol = multiple_scattering_solution(
        KA, D_OVER_A, terms=36, radius=RADIUS,
        amplitude=AMPLITUDE, density=DENSITY, gravity=GRAVITY,
    )
    ref = {"upstream": sol["upstream_complex"], "downstream": sol["downstream_complex"]}

    grading_runs = []
    for grading in (2.0, 2.5, 3.0):
        entry = _run(grading=grading)
        cmp = compare(entry["forces"], ref)
        grading_runs.append({
            "grading": grading,
            "panels_total": entry["panels_total"],
            "wall_time_s": entry["wall_time_s"],
            "forces": {k: _json_complex(v) for k, v in entry["forces"].items()},
            "worst_complex_rel_error": cmp["worst_complex_rel_error"],
            "upstream_modulus_rel_error": cmp["upstream"]["modulus_rel_error"],
            "downstream_modulus_rel_error": cmp["downstream"]["modulus_rel_error"],
        })
        print(f"grading={grading}: worst complex err {cmp['worst_complex_rel_error']:.4f}")

    draft_runs = []
    for draft_factor in (12.0, 16.0, 24.0):
        entry = _run(draft_factor=draft_factor)
        cmp = compare(entry["forces"], ref)
        draft_runs.append({
            "draft_factor": draft_factor,
            "exp_minus_2kdraft": math.exp(-2.0 * KA * draft_factor),
            "panels_total": entry["panels_total"],
            "wall_time_s": entry["wall_time_s"],
            "forces": {k: _json_complex(v) for k, v in entry["forces"].items()},
            "worst_complex_rel_error": cmp["worst_complex_rel_error"],
            "upstream_modulus_rel_error": cmp["upstream"]["modulus_rel_error"],
            "downstream_modulus_rel_error": cmp["downstream"]["modulus_rel_error"],
        })
        print(f"draft_factor={draft_factor}: worst complex err {cmp['worst_complex_rel_error']:.4f}")

    payload = {
        "case": "BEM-TWO-CYL-DIFF-MULTIPOLE",
        "mission_id": 33587,
        "mesh": {"n_theta": N_THETA, "n_levels": N_LEVELS},
        "grading_sensitivity": grading_runs,
        "draft_sensitivity": draft_runs,
        "interpretation": {
            "grading_spread_worst_complex": max(r["worst_complex_rel_error"] for r in grading_runs)
            - min(r["worst_complex_rel_error"] for r in grading_runs),
            "draft_spread_max_abs_force_diff": max(
                abs(complex(r["forces"]["upstream"]["real"], r["forces"]["upstream"]["imag"])
                    - complex(draft_runs[0]["forces"]["upstream"]["real"], draft_runs[0]["forces"]["upstream"]["imag"]))
                for r in draft_runs
            ),
        },
    }
    (HERE / "sensitivity.json").write_text(json.dumps(payload, indent=2))
    print("wrote", HERE / "sensitivity.json")


if __name__ == "__main__":
    main()
