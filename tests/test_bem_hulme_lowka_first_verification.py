"""Regression guard for the low-ka Hulme hemisphere anchor (mission 31302).

What this test protects
-----------------------
Mission 31302 found that the case drivers of missions 30601/31029 passed
``nu = ka**2`` to :func:`tensorbem.free_surface_solver3d.solve_radiation_3d`.
That argument is the *wavenumber* ``k`` (the solver forms
``omega = sqrt(g*nu)`` and the deep-water dispersion ``omega^2 = g k`` gives
``nu = k = ka/a``), so the old drivers solved the radiation problem at
``k = ka^2`` -- a factor 20 too small at ``ka = 0.05`` -- and then compared the
answer against a reference evaluated at ``ka``.  The resulting "PASS" was an
artefact of a wrong-frequency solve.

The guards below are deliberately cheap (one 256-panel cell) so that they can
run in CI:

* the driver convention is the wavenumber ``k = ka/a``;
* no driver in the tree may reintroduce ``nu = ka**2``;
* the solver itself reproduces the Hulme (1982) wave-free multipole reference
  to better than 5 % in surge and heave at ``ka = 0.05``;
* the reference series is self-converged well below the 5 % gate;
* the committed verdict is internally consistent with the committed results.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorbem.analytic import hulme_hemisphere_radiation  # noqa: E402
from tensorbem.free_surface_solver3d import (  # noqa: E402
    assemble_free_surface_operators_3d,
    solve_radiation_3d,
)
from tensorbem.geometry3d import hemisphere_hull_mesh  # noqa: E402

CASE_DIR = ROOT / "TensorBEM" / "benchmarks" / "BEM-HULME-HEMISPHERE-LOWKA"
DRIVER = CASE_DIR / "run.py"
RADIUS = 1.0
DENSITY = 1025.0
GRAVITY = 9.80665
NABLA = 2.0 * math.pi * RADIUS**3 / 3.0
REL_TOL = 0.05
REF_DRIFT_TOL = 0.05 / 20.0


def _load_driver():
    spec = importlib.util.spec_from_file_location("lowka_driver_m31302", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def driver():
    return _load_driver()


# --- the defect itself ----------------------------------------------------
def test_driver_nu_is_the_wavenumber(driver):
    """``nu`` must be k = ka/a, not ka**2."""
    for ka in (0.05, 0.1, 0.2, 0.5):
        assert driver.nu_for_ka(ka) == pytest.approx(ka / RADIUS, rel=1e-12)
        assert driver.nu_for_ka(ka) != pytest.approx(ka**2, rel=1e-12)


def _nu_pow_assignments(path: Path) -> list[str]:
    """AST scan: assignments to ``nu`` whose value is a ``**`` power."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Pow)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "nu":
                hits.append(f"line {node.lineno}: {ast.unparse(node)}")
    return hits


def test_no_driver_in_the_tree_reintroduces_nu_ka_squared():
    """The legacy control arm is allowed to use ``ka**2``; no other code may."""
    offenders = []
    for rel, allowed in (
        ("TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-LOWKA/run.py", ("_legacy_cell",)),
        ("TensorBEM/benchmarks/BEM-HULME-HEMISPHERE-RAD/run.py", ()),
        ("run_benchmark.py", ()),
    ):
        path = ROOT / rel
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        for hit in _nu_pow_assignments(path):
            lineno = int(hit.split(":")[0].split()[1])
            owner = ""
            tree = ast.parse(source)
            for func in ast.walk(tree):
                if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(getattr(n, "lineno", -1) == lineno for n in ast.walk(func)):
                        owner = func.name
                        break
            if owner in allowed:
                continue
            offenders.append(f"{rel}:{lineno} ({owner or 'module'}): {hit}")
    assert not offenders, "the wrong-frequency driver convention is back: " + "; ".join(offenders)


# --- physics ---------------------------------------------------------------
def test_solver_matches_hulme_series_in_surge_and_heave_at_ka_005():
    ka = 0.05
    mesh = hemisphere_hull_mesh(subdivisions=3, radius=RADIUS)
    nu = ka / RADIUS
    ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
    rad = solve_radiation_3d(
        mesh, nu, modes=(0, 2), density=DENSITY, gravity=GRAVITY, operators=ops
    )
    ref = hulme_hemisphere_radiation(
        ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY,
        n_terms=144, quad_order=288,
    )
    a11 = rad.added_mass[0, 0] / (DENSITY * NABLA)
    a33 = rad.added_mass[1, 1] / (DENSITY * NABLA)
    err11 = abs(a11 - ref.surge_added_mass_dimless) / abs(ref.surge_added_mass_dimless)
    err33 = abs(a33 - ref.heave_added_mass_dimless) / abs(ref.heave_added_mass_dimless)
    assert err11 <= REL_TOL, f"A11 error {err11:.4%} exceeds the 5 % gate"
    assert err33 <= REL_TOL, f"A33 error {err33:.4%} exceeds the 5 % gate"


def test_reference_series_is_self_converged_below_the_gate():
    for ka in (0.05, 0.2, 0.5):
        vals = {}
        for n in (144, 192):
            ref = hulme_hemisphere_radiation(
                ka, radius=RADIUS, amplitude=1.0, density=DENSITY, gravity=GRAVITY,
                n_terms=n, quad_order=max(2 * n, 288),
            )
            vals[n] = (ref.surge_added_mass_dimless, ref.heave_added_mass_dimless)
        drift = max(
            abs(b - a) / abs(b) for a, b in zip(vals[144], vals[192])
        )
        assert drift < REF_DRIFT_TOL, f"reference drift {drift:.3e} at ka={ka}"


# --- committed artefacts ---------------------------------------------------
@pytest.mark.skipif(
    not (CASE_DIR / "verdict.json").exists() or not (CASE_DIR / "results.json").exists(),
    reason="case artefacts not committed yet",
)
def test_committed_verdict_matches_committed_results():
    verdict = json.loads((CASE_DIR / "verdict.json").read_text(encoding="utf-8"))
    results = json.loads((CASE_DIR / "results.json").read_text(encoding="utf-8"))
    if isinstance(results, list):
        pytest.skip("legacy artefact schema (mission 30601): rerun the case driver")
    assert verdict["mission_id"] == 31302
    assert verdict["verdict"] in {"PASS", "FAIL"}
    worst = 0.0
    for cell in results["cells"]:
        for q in ("A11", "A33"):
            assert cell[f"err_{q}"] <= REL_TOL, (
                f"ka={cell['ka']} {q} error {cell[f'err_{q}']:.4%} exceeds the gate"
            )
            worst = max(worst, cell[f"err_{q}"])
    assert verdict["worst_rel_error"] == pytest.approx(worst, rel=1e-9)
    assert all(g["pass"] for g in verdict["gates"].values())
    # the nu convention that produced the committed cells
    for cell in results["cells"]:
        assert cell["nu"] == pytest.approx(cell["ka"] / RADIUS, rel=1e-12)
