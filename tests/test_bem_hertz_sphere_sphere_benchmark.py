"""Regression test for benchmark BEM-HERTZ-SPHERE-SPHERE (m32203, round 2).

Round 1 (m32198) reported "Solver not implemented" because the benchmark
runner imported a non-existent module ``tensorbem.hertz_contact``; the
Boussinesq BIE-QP solver has lived in ``tensorbem.elastic_contact`` since
m17114.  This test pins the corrected end-to-end path: the benchmark's own
``run_case`` must drive the real solver and reproduce the Hertz closed form
for the sphere-sphere combination law within the declared 2 % tolerance.

It fails on the round-1 runner (no ``run_case`` with this contract, solver
import unavailable) and passes on the corrected one.  The mesh is kept at the
coarsest ladder rung (n=100, ~1 s) so the test stays a unit test.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BENCH_RUN = HERE.parent / "benchmarks" / "BEM-HERTZ-SPHERE-SPHERE" / "run.py"
TOL = 0.02  # case.json declared tolerance


def _load_benchmark():
    assert BENCH_RUN.exists(), "benchmark runner missing at the canonical path"
    spec = importlib.util.spec_from_file_location(
        "bem_hertz_sphere_sphere_run", BENCH_RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_solver_path_reproduces_hertz_closed_form(tmp_path):
    mod = _load_benchmark()
    payload = mod.run_case(mod.DEFAULT_PARAMS, ladder=(100,), out_dir=tmp_path)

    # the reference is the Hertz closed form, not a solver output
    ref = payload["reference"]
    assert ref["a_m"] == pytest.approx(3.5700184909607803e-4, rel=1e-9)
    assert ref["delta_m"] == pytest.approx(1.9117548038702832e-5, rel=1e-9)
    assert ref["p0_Pa"] == pytest.approx(3.7462819105442386e9, rel=1e-9)

    got = payload["results"][-1]
    # the solver must actually have run (no "Solver not implemented" stub)
    assert got["load_N"] == pytest.approx(1000.0, rel=1e-6)
    for key in ("a_rel_error", "delta_rel_error", "p0_rel_error"):
        assert abs(got[key]) <= TOL, f"{key}={got[key]:+.4%} exceeds {TOL:.0%}"
    assert payload["verdict"]["pass"] is True
    # artifacts written next to the run
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "verdict.json").exists()


def test_benchmark_reference_matches_case_json():
    """The runner's closed form must agree with the values pinned in case.json."""
    mod = _load_benchmark()
    ref = mod.hertz_reference(1000.0, 0.01, 0.02, 200.0e9, 200.0e9, 0.3, 0.3)
    assert ref["R_eff_m"] == pytest.approx(0.006666666666666667, rel=1e-12)
    assert ref["E_star_Pa"] == pytest.approx(109890109890.1099, rel=1e-9)
