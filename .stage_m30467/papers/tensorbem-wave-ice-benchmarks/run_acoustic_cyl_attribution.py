#!/usr/bin/env python3
"""BEM-2D-ACOUSTIC-CYL grid/ka scan attribution (mission 30467, research plan T2).

Task: attribute the headline "BEM-2D-ACOUSTIC-CYL FAIL (97.3% worst rel err)"
by a ka x grid scan, separating the systematic-error source into
  (a) grid density  (mesh refinement),
  (b) frequency     (ka),
  (c) boundary treatment (Neumann/CHIEF + far-field representation).

External anchor: exact 2-D rigid-cylinder scattering, full/even Hankel (Mie)
series  p_s/p0 = A_0 H_0(kr) + 2 sum_{n>=1} A_n H_n(kr) cos(n theta),
A_n = -i^n J_n'(ka)/H_n'(ka)   (Morse & Ingard 1968, Ch.9).

Two configurations are evaluated:
  * CURRENT  -- the in-repo R2 solver (single+double layer far field, CHIEF
                auto).  This is the configuration the benchmark grades today.
  * R1-BUGGY -- the original R1 configuration that produced the headline FAIL:
                double-layer-ONLY far field (missing the single-layer term of
                the incident normal derivative) graded against the ONE-SIDED
                Hankel sum sum_{n=0..N} A_n H_n e^{i n theta} (which violates
                the rigid Neumann condition).  Re-running this reproduces the
                ~97% error and proves the headline FAIL is a coding/formulation
                bug, not a numerical (grid/frequency) limitation.

Reproduce (bit-for-bit):
    PYTHONPATH=src python3 papers/tensorbem-wave-ice-benchmarks/run_acoustic_cyl_attribution.py \
        --json papers/tensorbem-wave-ice-benchmarks/data/acoustic_cyl_attribution.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorbem.geometry import regular_polygon  # noqa: E402
from tensorbem.helmholtz import (  # noqa: E402
    assemble_helmholtz_double_layer,
    assemble_helmholtz_single_layer,
    solve_helmholtz_diffraction,
)

KA_VALUES = (0.5, 1.0, 2.0)
PANEL_LEVELS = (128, 512, 1024)
PANEL_NODES = 12
A_M = 0.1
GRADED_ANGLES = (0.0, math.pi / 2.0, math.pi)
FAR_FIELD_R_OVER_A = 10.0
N_TERMS = 60


def _json_default(obj):
    if isinstance(obj, (complex, np.complex128)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    if isinstance(obj, (np.float64, np.int64, np.bool_)):
        return obj.item()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def hankel_full(k, a, r, angles, n_terms=N_TERMS):
    """Full/even Hankel series p_s/p0 (correct rigid-cylinder reference)."""
    from scipy.special import jv, jvp, yv, yvp
    ka = k * a
    an = np.array([-1j**n * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka)) for n in range(n_terms)])
    hn = np.array([jv(n, k * r) + 1j * yv(n, k * r) for n in range(n_terms)])
    ns = np.arange(1, n_terms)
    return an[0] * hn[0] + 2.0 * np.sum(
        an[1:, None] * hn[1:, None] * np.cos(ns[:, None] * angles[None, :]), axis=0
    )


def hankel_one_sided(k, a, r, angles, n_terms=N_TERMS):
    """ONE-SIDED Hankel sum sum_{n=0..N} A_n H_n e^{i n theta} (the R1 spec bug:
    omits the e^{-i n theta} terms, violates the rigid Neumann condition)."""
    from scipy.special import jv, jvp, yv, yvp
    ka = k * a
    an = np.array([-1j**n * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka)) for n in range(n_terms)])
    hn = np.array([jv(n, k * r) + 1j * yv(n, k * r) for n in range(n_terms)])
    ns = np.arange(n_terms)
    return np.sum(an[:, None] * hn[:, None] * np.exp(1j * ns[:, None] * angles[None, :]), axis=0)


def far_field_current(mesh, k, scattered, targets, panel_nodes, incident_angle=0.0):
    """R2 (correct) far field: single-layer of incident normal derivative +
    double-layer of scattered boundary potential."""
    direction = np.array([math.cos(incident_angle), math.sin(incident_angle)])
    h_far = assemble_helmholtz_double_layer(mesh, k, targets=targets, panel_nodes=panel_nodes)
    s_far = assemble_helmholtz_single_layer(mesh, k, targets=targets, panel_nodes=panel_nodes)
    dphiI_dn = (1.0j * k * (mesh.normals @ direction)
                * np.exp(1.0j * k * (mesh.centers @ direction)))
    return -s_far @ dphiI_dn - h_far @ scattered


def far_field_r1_buggy(mesh, k, scattered, targets, panel_nodes):
    """R1 (buggy) far field: double-layer ONLY, missing the single-layer term
    -int G dp_I/dn ds.  This is the O(1) error source of the headline FAIL."""
    h_far = assemble_helmholtz_double_layer(mesh, k, targets=targets, panel_nodes=panel_nodes)
    return -h_far @ scattered


def solve_scattered(mesh, k, panel_nodes):
    result = solve_helmholtz_diffraction(
        mesh, k, incident_angle=0.0, panel_nodes=panel_nodes, chief_points="auto"
    )
    return result.scattered_potential, result


def cell_current(ka, panels):
    """One ka x grid cell with the CURRENT (R2) solver."""
    a = A_M
    k = ka / a
    mesh = regular_polygon(panels, a)
    scattered, result = solve_scattered(mesh, k, PANEL_NODES)
    r_far = FAR_FIELD_R_OVER_A * a
    angles = np.array(GRADED_ANGLES)
    points = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))
    ps = far_field_current(mesh, k, scattered, points, PANEL_NODES)
    ref = hankel_full(k, a, r_far, angles)
    rel = [float(abs(abs(g) - abs(r)) / abs(r)) for g, r in zip(ps, ref)]
    return {
        "ka": ka,
        "panels": int(panels),
        "h_max_over_a": float(np.max(mesh.lengths) / a),
        "condition_number": float(result.condition_number),
        "boundary_relative_residual": float(result.boundary_relative_residual),
        "abs_ps_far": [float(abs(v)) for v in ps],
        "abs_ps_ref": [float(abs(v)) for v in ref],
        "rel_errors": rel,
        "worst_rel_error": float(max(rel)),
    }


def cell_r1_buggy(ka, panels):
    """One ka x grid cell with the R1 (buggy) configuration: double-layer-only
    far field graded against the one-sided Hankel sum."""
    a = A_M
    k = ka / a
    mesh = regular_polygon(panels, a)
    scattered, _ = solve_scattered(mesh, k, PANEL_NODES)
    r_far = FAR_FIELD_R_OVER_A * a
    angles = np.array(GRADED_ANGLES)
    points = np.column_stack((r_far * np.cos(angles), r_far * np.sin(angles)))
    ps = far_field_r1_buggy(mesh, k, scattered, points, PANEL_NODES)
    ref = hankel_one_sided(k, a, r_far, angles)
    rel = [float(abs(abs(g) - abs(r)) / abs(r)) for g, r in zip(ps, ref)]
    return {
        "ka": ka,
        "panels": int(panels),
        "abs_ps_far": [float(abs(v)) for v in ps],
        "abs_ps_ref": [float(abs(v)) for v in ref],
        "rel_errors": rel,
        "worst_rel_error": float(max(rel)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=str(HERE / "data" / "acoustic_cyl_attribution.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    current = {}
    r1 = {}
    for ka in KA_VALUES:
        current[str(ka)] = {}
        r1[str(ka)] = {}
        for panels in PANEL_LEVELS:
            c = cell_current(ka, panels)
            current[str(ka)][str(panels)] = c
            b = cell_r1_buggy(ka, panels)
            r1[str(ka)][str(panels)] = b
            print(f"ka={ka} panels={panels}: current worst={c['worst_rel_error']:.3e} "
                  f"r1 worst={b['worst_rel_error']:.3e}", flush=True)
    wall = time.perf_counter() - t0

    # Reference values per ka (full/even Hankel, the external anchor).
    ref_per_ka = {}
    for ka in KA_VALUES:
        k = ka / A_M
        r_far = FAR_FIELD_R_OVER_A * A_M
        angles = np.array(GRADED_ANGLES)
        vals = hankel_full(k, A_M, r_far, angles)
        ref_per_ka[str(ka)] = {
            "abs_ps_theta_0": float(abs(vals[0])),
            "abs_ps_theta_pi_over_2": float(abs(vals[1])),
            "abs_ps_theta_pi": float(abs(vals[2])),
        }

    # Matrix of worst rel errors.
    def matrix_of(cells):
        return {
            str(ka): {str(p): cells[str(ka)][str(p)]["worst_rel_error"]
                      for p in PANEL_LEVELS}
            for ka in KA_VALUES
        }

    cur_mat = matrix_of(current)
    r1_mat = matrix_of(r1)
    cur_worst_all = max(v for row in cur_mat.values() for v in row.values())
    r1_worst_all = max(v for row in r1_mat.values() for v in row.values())

    # Convergence order per ka (current solver), from the 3 panel levels.
    conv_order = {}
    for ka in KA_VALUES:
        e = [cur_mat[str(ka)][str(p)] for p in PANEL_LEVELS]
        orders = []
        for i in range(1, len(PANEL_LEVELS)):
            if e[i] > 0 and e[i - 1] > 0:
                orders.append(math.log(e[i - 1] / e[i]) /
                               math.log(PANEL_LEVELS[i] / PANEL_LEVELS[i - 1]))
        conv_order[str(ka)] = orders

    out = {
        "case": "BEM-2D-ACOUSTIC-CYL-ATTRIBUTION",
        "mission_id": 30467,
        "research_plan_task": "T2 (tensorbem-wave-ice-benchmarks)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "params": {
            "a_m": A_M,
            "ka_values": list(KA_VALUES),
            "panel_levels": list(PANEL_LEVELS),
            "panel_nodes": PANEL_NODES,
            "far_field_r_over_a": FAR_FIELD_R_OVER_A,
            "graded_angles_rad": [float(x) for x in GRADED_ANGLES],
            "n_hankel_terms": N_TERMS,
        },
        "reference": {
            "source": ("Exact 2-D rigid-cylinder scattering, full/even Hankel (Mie) series "
                       "A_0 H_0 + 2 sum_{n>=1} A_n H_n cos(n theta), "
                       "A_n=-i^n J_n'(ka)/H_n'(ka); Morse & Ingard (1968) Ch.9"),
            "per_ka_abs_ps_r10a": ref_per_ka,
        },
        "matrix_current_solver": {
            "description": ("CURRENT in-repo R2 solver (single+double layer far field, "
                            "CHIEF auto) vs full/even Hankel anchor; worst of 3 graded angles."),
            "rows": "ka", "cols": "panels",
            "worst_rel_error": cur_mat,
            "detail": current,
            "convergence_order_per_ka": conv_order,
            "worst_over_all_cells": cur_worst_all,
        },
        "matrix_r1_buggy_reproduction": {
            "description": ("R1 configuration that produced the headline FAIL: double-layer-ONLY "
                            "far field (missing single-layer term of incident normal derivative) "
                            "graded against the ONE-SIDED Hankel sum (violates rigid Neumann BC)."),
            "rows": "ka", "cols": "panels",
            "worst_rel_error": r1_mat,
            "detail": r1,
            "worst_over_all_cells": r1_worst_all,
        },
        "wall_seconds": wall,
    }

    # Attribution (filled after seeing the numbers; see build step below).
    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=_json_default) + "\n")
    print(json.dumps({
        "current_worst_all": cur_worst_all,
        "r1_worst_all": r1_worst_all,
        "wall_seconds": wall,
        "json": str(out_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
