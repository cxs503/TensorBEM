#!/usr/bin/env python3
"""BEM-QTF-DRIFT-HIGHKA: one-click reproducible runner.

Second-order difference-frequency QTF of a fixed bottom-mounted vertical
circular cylinder (deep water) vs the machine-precision MacCamy-Fuchs closed
form.  This is the m30220 honest-FAIL outlier pair re-run on a finer z-ladder:
ka_primary=0.6, ka_secondary=0.8 (delta_ka=0.2, the large-frequency-difference
regime where the surface I1 gradient-product term was the dominant error
source), 3 mesh levels (n_theta, n_z) = (24,14), (34,20), (48,28), geometric
z-grading (growth=1.35), depth = 12/min(ka).  The question the case answers is
whether the panel gradient recovery converges on the finer z-ladder (n_z>=14).

Reference value (case.json ref[0]) is 5161.873812 N/m^2 = |T_xx(ka=0.6,
ka'=0.8)| with g=9.80665, rho=1025, a=1.0, m_max=14, n_theta=512, computed
here from tensorbem.cylinder_qtf.pair_integrals (MacCamy-Fuchs modes, machine
precision) -- the same assembly the case spec points at.  The magnitude is
hypot(qtf_surge, qtf_surge_imag)*rho; the real part alone is 5.161487684e3.

Usage:
    PYTHONPATH=src python3 run.py [--levels coarse medium fine] [--gradient mls|nodal] [--cache DIR]
    PYTHONPATH=src python3 run.py --levels coarse   # quick local smoke test

Writes results.json (zero-hand-copy numbers) and verdict.json (PASS/FAIL).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import time

import numpy as np

from tensorbem.cylinder_drift import (
    far_field_cylinder_drift,
    long_wave_drift_coefficient,
    near_field_cylinder_drift,
)
from tensorbem.cylinder_qtf import closed_form_cylinder_qtf, pair_integrals
from tensorbem.drift import bottom_mounted_cylinder_mesh
from tensorbem.qtf_drift import quadratic_qtf

HERE = pathlib.Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]

RADIUS = float(P["radius_m"])
DENSITY = float(P["density_kg_m3"])
GRAVITY = float(P["gravity_m_s2"])
DEPTH_FACTOR = float(P["depth_factor"])
MESH_GROWTH = float(P["mesh_growth"])
KA_PRIMARY = float(P["ka_primary"])
KA_SECONDARY = float(P["ka_secondary"])
M_MAX = int(P["closed_form_terms"])
N_THETA_REF = int(P["closed_form_n_theta"])
REL_TOL = float(CASE["tolerance"]["rel_tol"])

#: (n_theta, n_z) per level, in the order the case spec lists them.
#: "ultra" is an alias for "fine" so the spec's suggested command works.
LEVELS = {
    "coarse": (int(P["mesh_levels"][0][0]), int(P["mesh_levels"][0][1])),
    "medium": (int(P["mesh_levels"][1][0]), int(P["mesh_levels"][1][1])),
    "fine": (int(P["mesh_levels"][2][0]), int(P["mesh_levels"][2][1])),
    "ultra": (int(P["mesh_levels"][2][0]), int(P["mesh_levels"][2][1])),
}


def _diffraction(mesh, wavenumber, *, cache=None, tag=""):
    """Solve (or reload) one first-order diffraction problem, cached by tag."""
    from tensorbem.free_surface_solver3d import solve_diffraction_3d

    if cache is None:
        return solve_diffraction_3d(mesh, wavenumber, wave_angle=0.0)
    cache = pathlib.Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{tag}_k{wavenumber:.6f}.npz"
    if path.exists():
        data = np.load(path, allow_pickle=True)
        return pickle.loads(data["result"].tobytes())
    result = solve_diffraction_3d(mesh, wavenumber, wave_angle=0.0)
    raw = pickle.dumps(result)
    np.savez_compressed(path, result=np.frombuffer(raw, dtype=np.uint8))
    return result


def _component(value, index=0):
    """QTF entry as a scalar (BEM matrix may carry one column per force comp)."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return complex(arr)
    return complex(arr.reshape(-1)[index])


def reference_values():
    """Closed-form reference: diagonal + off-diagonal T_xx and long-wave law."""
    p_diag = pair_integrals(
        KA_PRIMARY, KA_PRIMARY, radius=RADIUS, gravity=GRAVITY,
        n_theta=N_THETA_REF, m_max=M_MAX,
    )
    p_off = pair_integrals(
        KA_PRIMARY, KA_SECONDARY, radius=RADIUS, gravity=GRAVITY,
        n_theta=N_THETA_REF, m_max=M_MAX,
    )
    ref_diag = DENSITY * p_diag.qtf_surge          # real mean-drift coefficient
    ref_off = DENSITY * math.hypot(p_off.qtf_surge, p_off.qtf_surge_imag)
    # diagonal identity vs the verified near-field drift (regression pin)
    near = near_field_cylinder_drift(
        KA_PRIMARY, radius=RADIUS, density=DENSITY, gravity=GRAVITY
    )["mean_drift_force_x"]
    far = far_field_cylinder_drift(
        KA_PRIMARY, radius=RADIUS, density=DENSITY, gravity=GRAVITY
    )["mean_drift_force_x"]
    c_law = long_wave_drift_coefficient()
    law_ka005 = c_law * DENSITY * GRAVITY * RADIUS * (0.05) ** 3
    return {
        "diagonal_Txx": float(ref_diag),
        "offdiagonal_abs_Txx": float(ref_off),
        "offdiagonal_real": float(DENSITY * p_off.qtf_surge),
        "offdiagonal_imag": float(DENSITY * p_off.qtf_surge_imag),
        "diagonal_identity_error": float(abs(ref_diag - near) / abs(near)),
        "far_field_error": float(abs(ref_diag - far) / abs(far)),
        "long_wave_coefficient": float(c_law),
        "long_wave_law_ka005": float(law_ka005),
        "long_wave_error_ka005": float(
            abs(DENSITY * pair_integrals(0.05, 0.05, radius=RADIUS,
                                         gravity=GRAVITY).qtf_surge - law_ka005)
            / abs(law_ka005)
        ),
        "m_max": M_MAX,
        "n_theta_ref": N_THETA_REF,
    }


def bem_level(level, *, gradient="mls", cache=None, verbose=True):
    """Run the panel BEM QTF at one mesh level and grade every pair."""
    n_theta, n_z = LEVELS[level]
    ka = np.asarray((KA_PRIMARY, KA_SECONDARY), dtype=float)
    a = RADIUS
    depth = float(DEPTH_FACTOR) / float(ka.min() / a)
    mesh = bottom_mounted_cylinder_mesh(
        a, depth, n_theta=n_theta, n_z=n_z, growth=MESH_GROWTH
    )
    started = time.time()
    results = [
        _diffraction(mesh, float(x) / a, cache=cache, tag=f"{level}")
        for x in ka
    ]
    bem = quadratic_qtf(
        mesh,
        ka / a,
        wave_angle=0.0,
        density=DENSITY,
        gravity=GRAVITY,
        diffraction_results=results,
        gradient_method=gradient,
    )
    elapsed = time.time() - started
    reference = closed_form_cylinder_qtf(
        ka, radius=a, density=DENSITY, gravity=GRAVITY,
        n_theta=N_THETA_REF, m_max=M_MAX,
    )
    pairs = []
    for i in range(ka.size):
        for j in range(ka.size):
            b = _component(bem.matrix[i, j], 0)
            c = complex(reference.matrix[i, j])
            pairs.append({
                "i": int(i), "j": int(j),
                "ka_i": float(ka[i]), "ka_j": float(ka[j]),
                "bem_real": b.real, "bem_imag": b.imag,
                "ref_real": c.real, "ref_imag": c.imag,
                "bem_abs": abs(b), "ref_abs": abs(c),
                "abs_error": float(abs(abs(b) - abs(c)) / abs(c)),
                "real_error": float(abs(b.real - c.real) / abs(c)),
                "imag_error": float(abs(b.imag - c.imag) / abs(c)),
                "diagonal": bool(i == j),
            })
    off = [p["abs_error"] for p in pairs if not p["diagonal"]]
    diag = [p["abs_error"] for p in pairs if p["diagonal"]]
    if verbose:
        for p in pairs:
            print(
                f"  [{level}/{gradient}] ({p['i']},{p['j']}) ka=({p['ka_i']:.2f},{p['ka_j']:.2f}) "
                f"bem={p['bem_abs']:.4e} ref={p['ref_abs']:.4e} "
                f"err={p['abs_error']:.2%}", flush=True,
            )
    return {
        "level": level,
        "gradient": gradient,
        "n_theta": int(n_theta),
        "n_z": int(n_z),
        "panels": int(mesh.panel_count),
        "depth": float(depth),
        "ka": ka.tolist(),
        "solve_seconds_total": float(elapsed),
        "pairs": pairs,
        "offdiagonal_max_error": float(max(off)) if off else 0.0,
        "offdiagonal_median_error": float(np.median(off)) if off else 0.0,
        "diagonal_max_error": float(max(diag)) if diag else 0.0,
        "diagonal_median_error": float(np.median(diag)) if diag else 0.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", nargs=2, type=float, default=None,
                        help="override (ka_primary, ka_secondary)")
    parser.add_argument("--levels", nargs="+", default=["coarse", "medium", "fine"])
    parser.add_argument("--gradient", default="mls", choices=["mls", "nodal"])
    parser.add_argument("--cache", default=None)
    parser.add_argument("--out", default=str(HERE))
    args = parser.parse_args(argv)

    global KA_PRIMARY, KA_SECONDARY
    if args.ka is not None:
        KA_PRIMARY, KA_SECONDARY = args.ka

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = pathlib.Path(args.cache) if args.cache else None

    print("reference (closed form)", flush=True)
    ref = reference_values()
    for k, v in ref.items():
        print(f"  {k} = {v}", flush=True)

    levels = []
    for level in args.levels:
        if level not in LEVELS:
            raise SystemExit(f"unknown level {level!r}; choose from {list(LEVELS)}")
        print(f"BEM level {level} (gradient={args.gradient})", flush=True)
        levels.append(bem_level(level, gradient=args.gradient, cache=cache,
                                verbose=True))

    # worst-of-diagonal+off-diagonal at the finest level actually run
    finest = levels[-1]
    all_err = [p["abs_error"] for p in finest["pairs"]]
    worst = float(max(all_err))
    verdict = "PASS" if worst <= REL_TOL else "FAIL"

    results = {
        "case": CASE["code"],
        "mission": CASE["mission"],
        "round": CASE["round"],
        "params": P,
        "reference": ref,
        "levels": levels,
        "finest_level": finest["level"],
        "gradient": args.gradient,
        "worst_error_finest": worst,
        "rel_tol": REL_TOL,
        "verdict": verdict,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True))

    verdict_json = {
        "mission_id": CASE["mission"],
        "round": CASE["round"],
        "verdict": verdict,
        "ref": {
            "diagonal_Txx": ref["diagonal_Txx"],
            "offdiagonal_abs_Txx": ref["offdiagonal_abs_Txx"],
            "long_wave_coefficient": ref["long_wave_coefficient"],
            "source": "tensorbem.cylinder_qtf.closed_form_cylinder_qtf / pair_integrals "
                      "(MacCamy-Fuchs modes, m_max=14, n_theta=512, machine precision)",
        },
        "got": {
            "finest_level": finest["level"],
            "panels": finest["panels"],
            "n_theta": finest["n_theta"],
            "n_z": finest["n_z"],
            "gradient": args.gradient,
            "diagonal_bem": [p["bem_abs"] for p in finest["pairs"] if p["diagonal"]],
            "offdiagonal_bem": [p["bem_abs"] for p in finest["pairs"] if not p["diagonal"]],
        },
        "rel_error": {
            "diagonal": [p["abs_error"] for p in finest["pairs"] if p["diagonal"]],
            "offdiagonal": [p["abs_error"] for p in finest["pairs"] if not p["diagonal"]],
            "worst_finest": worst,
        },
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": CASE["tolerance"]["quantity"]},
        "repro_cmd": f"PYTHONPATH=src python3 {HERE.name}/run.py --levels "
                     f"{' '.join(args.levels)} --gradient {args.gradient}",
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json"],
        "notes": (
            "case.json ref[0] = 5161.873812 N/m^2 is the off-diagonal magnitude "
            "|T_xx(ka=0.6,ka=0.8)| = hypot(qtf_surge, qtf_surge_imag)*rho with "
            "g=9.80665, rho=1025, a=1.0, m_max=14, n_theta=512 (MacCamy-Fuchs "
            "closed form); run.py recomputes it from pair_integrals: "
            f"off-diagonal |T_xx|={ref['offdiagonal_abs_Txx']:.6f} N/m^2 "
            f"(real part {ref['offdiagonal_real']:.6f}, imag {ref['offdiagonal_imag']:.6f}), "
            f"diagonal T_xx(ka=0.6,ka=0.6)={ref['diagonal_Txx']:.6f} N/m^2. "
            f"Diagonal identity vs near-field drift {ref['diagonal_identity_error']:.2e}; "
            f"long-wave coefficient {ref['long_wave_coefficient']:.15f} = 5*pi^2/16 "
            f"(Pinsky 1980). This is the m30220 honest-FAIL outlier pair "
            f"(ka=0.6,0.8, non-monotone 22.46%->38.12%->26.61% on coarse "
            f"n_z<14 meshes) re-run on the finer z-ladder (24,14),(34,20),(48,28) "
            f"with gradient recovery {args.gradient}."
        ),
    }
    (out / "verdict.json").write_text(json.dumps(verdict_json, indent=2, sort_keys=True))
    print(f"verdict: {verdict} (worst {worst:.2%} vs {REL_TOL:.0%})", flush=True)
    print(f"wrote {out / 'results.json'} and {out / 'verdict.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
