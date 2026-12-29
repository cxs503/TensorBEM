"""Regression guard for benchmark BEM-QTF-DRIFT-OFFDIAG (mission m35893).

Three things are pinned:

1. The mesh accessors the nodal gradient recovery needs (``vertex_count`` and
   ``v0/v1/v2``) exist on the ``bottom_mounted_cylinder_mesh`` output and on
   ``SurfaceMesh3D`` -- without them
   ``panel_surface_gradient(..., method="nodal")`` raised ``AttributeError``.
2. The production off-diagonal QTF assembly (``quadratic_qtf`` with nodal
   recovery on ``bottom_mounted_cylinder_mesh``) stays within the benchmark
   tolerance (rel_tol = 0.10) of the MacCamy-Fuchs closed form ``|T_xx|`` at
   the graded configuration of ``case.json``.
3. None of the three pairs silently collapses onto the other documented
   numbers: the panel assembly must NOT match the design-card placeholder
   values (which are ~50% off the closed form), i.e. a reference-value
   regression is detectable.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
BENCH = REPO_ROOT / "benchmarks" / "BEM-QTF-DRIFT-OFFDIAG"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorbem.drift import bottom_mounted_cylinder_mesh  # noqa: E402
from tensorbem.geometry3d import SurfaceMesh3D  # noqa: E402


def _load_runner():
    spec = importlib.util.spec_from_file_location("qtf_offdiag_run", BENCH / "run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_mesh_accessors_present():
    mesh = bottom_mounted_cylinder_mesh(1.0, 4.0, n_theta=12, n_z=4, growth=1.4)
    assert mesh.vertex_count == mesh.vertices.shape[0]
    for face_index in (0, mesh.panel_count - 1):
        assert np.allclose(mesh.v0[face_index], mesh.vertices[mesh.faces[face_index, 0]])
        assert np.allclose(mesh.v1[face_index], mesh.vertices[mesh.faces[face_index, 1]])
        assert np.allclose(mesh.v2[face_index], mesh.vertices[mesh.faces[face_index, 2]])
    surface = SurfaceMesh3D(mesh.vertices, mesh.faces)
    assert surface.vertex_count == mesh.vertex_count
    assert np.allclose(surface.v0, mesh.v0)


def test_offdiag_qtf_matches_closed_form_at_graded_config():
    runner = _load_runner()
    case = json.loads((BENCH / "case.json").read_text())
    p = case["params"]
    pairs = [tuple(x) for x in p["ka_pairs"]]
    graded = p["graded_config"]
    radius, gravity = p["radius_m"], p["g_m_s2"]

    got, diag = runner.mesh_qtf_abs(
        pairs,
        n_theta=graded["n_theta"],
        n_z=graded["n_z"],
        depth=p["depth_factor"] * radius,
        growth=p["growth"],
        radius=radius,
        gravity=gravity,
        density=p["rho_kg_m3"],
        m_max=p["m_max"],
        gradient_method=p["gradient_method"],
    )
    assert diag["panels"] == 2 * graded["n_theta"] * graded["n_z"] + graded["n_theta"]

    rel_tol = case["tolerance"]["rel_tol"]
    for ka_i, ka_j in pairs:
        entry = next(e for e in case["ref"]
                     if e["quantity"].startswith(f"|T_xx(ka={ka_i}, ka={ka_j})|"))
        ref = entry["value"]
        value = got[(ka_i, ka_j)]["abs"]
        rel = abs(value - ref) / abs(ref)
        assert rel <= rel_tol, f"ka=({ka_i},{ka_j}): rel={rel:.4f}"
        # the closed form is genuinely complex off-diagonal -> phase is exercised
        assert abs(got[(ka_i, ka_j)]["im"]) > 0.0
        # the placeholder design value must NOT be what the assembly reproduces
        assert abs(value - entry["design_value"]) / abs(entry["design_value"]) > 0.1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
