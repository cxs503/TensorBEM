#!/usr/bin/env python3
"""Dean (1948) 2-D diffraction: pressure-field comparison on the cylinder surface.

Case (identical to m30299 case.json): submerged circular cylinder, radius
a = 1 m, axis at (0, -2 m), ka = 0.6, amplitude 1 m, deep water, rho = 1025,
g = 9.80665.  Time factor exp(-i*omega*t), omega = sqrt(g*k).

Solvers
-------
BEM   : tensorbem.free_surface_solver.solve_diffraction_indirect
        (single-layer free-surface BEM, the correct water-wave formulation).
REF   : tensorbem.free_surface_solver.diffraction_reference
        (independent MFS with interior point sources -- a different numerical
        method, not the BEM solver).

Reference pressure field
------------------------
p = i*rho*omega*phi_total on the cylinder surface (panel centres).  The MFS
reference is certified against the Dean (1948) closed form by requiring its
excitation force to match dean_cylinder_diffraction's force to < 1e-3 relative
(anti-circularity gate: the MFS force is an independent integral, the Dean
force is the closed-form 2*i*pi*rho*g*a*A*exp(-k*f)*c_1).

Error metric (predeclared): relative L2 error of the complex pressure field
  err = ||p_bem - p_ref||_2 / ||p_ref||_2
plus the max pointwise relative error.  Gate: err < 5 % (honest FAIL allowed).

NOTE on the m30299 archived case: it used the raw 2-D Helmholtz double-layer
solver (assemble_helmholtz_double_layer), which does NOT enforce the
free-surface boundary condition; its 209 % force error is a solver-formulation
mismatch, not a discretisation error.  This script uses the correct
water-wave solver.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from tensorbem import (  # noqa: E402
    dean_cylinder_diffraction,
    diffraction_reference,
    solve_diffraction_indirect,
)
from tensorbem.benchmarks.ursell_cylinder import submerged_circle_mesh  # noqa: E402

# --- case parameters (identical to m30299 case.json) -------------------------
RADIUS = 1.0
SUBMERGENCE = 2.0
KA = 0.6
AMPLITUDE = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
PANELS = 128
PANEL_NODES = 16
SOURCE_COUNT = 48


def main() -> int:
    a, f, k = RADIUS, SUBMERGENCE, KA / RADIUS
    omega = math.sqrt(GRAVITY * k)

    mesh = submerged_circle_mesh(PANELS, RADIUS, SUBMERGENCE)

    # --- BEM (correct water-wave solver) -------------------------------------
    bem = solve_diffraction_indirect(
        mesh, k, amplitude=AMPLITUDE, density=DENSITY, gravity=GRAVITY,
        direction=1, panel_nodes=PANEL_NODES,
    )
    p_bem = 1j * DENSITY * omega * bem.total_potential

    # --- MFS reference (independent method) ----------------------------------
    ref = diffraction_reference(
        mesh, k, amplitude=AMPLITUDE, source_count=SOURCE_COUNT,
        density=DENSITY, gravity=GRAVITY, direction=1,
    )
    p_ref = 1j * DENSITY * omega * ref.total_potential

    # --- anti-circularity: MFS force must match Dean closed form -------------
    dean = dean_cylinder_diffraction(
        radius=RADIUS, submergence=SUBMERGENCE, ka=KA,
        amplitude=AMPLITUDE, density=DENSITY, gravity=GRAVITY, terms=40,
    )
    Fx_dean = complex(dean["force_x"])
    Fz_dean = complex(dean["force_z"])
    Fx_mfs = complex(ref.excitation_force[0])
    Fz_mfs = complex(ref.excitation_force[1])
    Fx_bem = complex(bem.excitation_force[0])
    Fz_bem = complex(bem.excitation_force[1])
    mfx = abs(Fx_mfs - Fx_dean) / abs(Fx_dean)
    mfz = abs(Fz_mfs - Fz_dean) / abs(Fz_dean)
    SELF_GATE = 1e-3
    selfcheck_pass = bool(max(mfx, mfz) < SELF_GATE)
    # BEM force vs Dean closed form (the m30299 quantity, now with the right solver)
    bfx = abs(Fx_bem - Fx_dean) / abs(Fx_dean)
    bfz = abs(Fz_bem - Fz_dean) / abs(Fz_dean)

    # --- pressure-field error (BEM vs MFS reference) --------------------------
    l2_err = float(np.linalg.norm(p_bem - p_ref) / np.linalg.norm(p_ref))
    pointwise = np.abs(p_bem - p_ref) / np.maximum(np.abs(p_ref), 1e-300)
    max_pw = float(np.max(pointwise))
    mean_p_ref = float(np.mean(np.abs(p_ref)))
    mean_p_bem = float(np.mean(np.abs(p_bem)))

    # angular stations (about the cylinder axis) for the record
    theta = np.arctan2(mesh.centers[:, 1] + SUBMERGENCE, mesh.centers[:, 0])

    out = {
        "case": "DEAN-2D-DIFFRACTION-PRESSURE-FIELD",
        "mission_id": 30392,
        "params": {
            "radius_m": RADIUS, "submergence_m": SUBMERGENCE, "ka": KA,
            "amplitude_m": AMPLITUDE, "density_kg_m3": DENSITY,
            "gravity_m_s2": GRAVITY, "omega_rads": omega,
            "panels": PANELS, "panel_nodes": PANEL_NODES,
            "mfs_source_count": SOURCE_COUNT,
        },
        "reference": {
            "source": "Dean (1948); Ursell (1950); Ogilvie (1963)",
            "method": ("MFS independent reference (diffraction_reference), "
                       "certified against the Dean closed-form force; "
                       "p = i*rho*omega*phi_total; time factor exp(-i*omega*t)"),
        },
        "anti_circularity_selfcheck": {
            "note": ("MFS excitation force must match the independent Dean "
                     "closed-form force (2*i*pi*rho*g*a*A*exp(-k*f)*c_1)"),
            "Fx_mfs": str(Fx_mfs), "Fx_dean": str(Fx_dean), "Fx_rel_diff": mfx,
            "Fz_mfs": str(Fz_mfs), "Fz_dean": str(Fz_dean), "Fz_rel_diff": mfz,
            "gate": SELF_GATE, "pass": selfcheck_pass,
        },
        "bem_force_vs_dean_closed_form": {
            "note": ("m30299 quantity recomputed with the correct water-wave "
                     "solver (m30299 used the raw Helmholtz solver -> 209 % FAIL)"),
            "Fx_bem": str(Fx_bem), "Fx_rel_err": bfx,
            "Fz_bem": str(Fz_bem), "Fz_rel_err": bfz,
        },
        "bem_diagnostics": {
            "condition_number": bem.condition_number,
            "relative_residual": bem.relative_residual,
            "energy_balance_error": bem.energy_balance_error,
            "reflection_coefficient": str(bem.reflection_coefficient),
            "transmission_coefficient": str(bem.transmission_coefficient),
        },
        "pressure_field": {
            "l2_relative_error": l2_err,
            "max_pointwise_relative_error": max_pw,
            "mean_abs_p_ref": mean_p_ref,
            "mean_abs_p_bem": mean_p_bem,
            "gate": 0.05,
            "pass": bool(l2_err < 0.05 and selfcheck_pass),
        },
        "fields": {
            "theta": theta.tolist(),
            "p_bem_re": p_bem.real.tolist(),
            "p_bem_im": p_bem.imag.tolist(),
            "p_ref_re": p_ref.real.tolist(),
            "p_ref_im": p_ref.imag.tolist(),
        },
    }
    here = Path(__file__).resolve().parent
    (here / "results_pressure.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "anti_circularity_selfcheck": out["anti_circularity_selfcheck"],
        "bem_force_vs_dean_closed_form": out["bem_force_vs_dean_closed_form"],
        "pressure_field": out["pressure_field"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
