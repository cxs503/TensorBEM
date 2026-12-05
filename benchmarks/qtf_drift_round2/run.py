"""BEM-QTF-DRIFT round 2 (m30220): off-diagonal convergence pathology probe.

Reruns the off-diagonal |T_xx| of the fixed bottom-mounted cylinder on a mesh
ladder with n_theta >= 32 (the m30071 next_round anti-aliasing path for the
m_max=14 MacCamy-Fuchs modes), decomposes the error into the surface (I1) and
waterline (I2) quadratic-pressure terms, and grades whether the error decreases
monotonically with refinement.  This decides C2 of the acceptance criteria:

    * monotone decrease  -> "discrete convergence pathology" (negative ledger)
    * no decrease         -> "implementation defect" (fix order)

The reference is the machine-precision closed form of
:mod:`tensorbem.cylinder_qtf` (MacCamy-Fuchs modes); the reference values and
the 10 % case tolerance are NOT changed (honest-FAIL of m30071 is preserved).

Run::

    PYTHONPATH=src python3 -m benchmarks.qtf_drift_round2.run \
        --out benchmarks/qtf_drift_round2/results.json \
        --cache artifacts/qtf_drift_round2/cache
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensorbem.cylinder_drift import cylinder_wall_field
from tensorbem.cylinder_qtf import pair_integrals
from tensorbem.drift import bottom_mounted_cylinder_mesh, panel_surface_gradient
from tensorbem.free_surface_solver3d import solve_diffraction_3d
from tensorbem.qtf_drift import _resolve_normals, waterline_elevations

RHO = 1025.0
G = 9.81
RADIUS = 1.0
DEPTH_FACTOR = 12.0

#: (n_theta, n_z) ladder; all round-2 levels have n_theta >= 32 (anti-aliasing).
LEVELS = {
    "coarse": (16, 10),   # m30071 baseline
    "medium": (24, 14),   # m30071 baseline
    "r2a": (32, 10),
    "r2b": (36, 12),
    "r2c": (40, 14),
}
KA_GRIDS = {
    "main": (0.4, 0.6, 0.8),          # m30071 frequency set
    "small_delta": (0.4, 0.45, 0.5),  # smaller frequency separation
    "high_ka": (0.8, 0.9, 1.0),       # higher ka
}


def _diffraction(mesh, wavenumber, *, cache=None, tag=""):
    """Solve (or reload) one first-order diffraction problem."""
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


def closed_form_terms(ka_i: float, ka_j: float) -> dict:
    """Closed-form surface (I1) and waterline (I2) terms of one pair (complex)."""
    a = RADIUS
    n_th = 512
    theta = (2.0 * math.pi / n_th) * np.arange(n_th, dtype=float)
    dtheta = 2.0 * math.pi / n_th
    f_i = cylinder_wall_field(ka_i, theta, m_max=14)
    f_j = cylinder_wall_field(ka_j, theta, m_max=14)
    k_i = ka_i / a
    k_j = ka_j / a
    psi_prod = f_i["psi"] * np.conj(f_j["psi"])
    dtheta_prod = f_i["dpsi_dtheta"] * np.conj(f_j["dpsi_dtheta"])
    i1 = complex(np.sum((dtheta_prod / a**2 + k_i * k_j * psi_prod) * np.cos(theta)) * dtheta)
    i2 = complex(np.sum(psi_prod * np.cos(theta)) * dtheta)
    omega_i = math.sqrt(G * k_i)
    omega_j = math.sqrt(G * k_j)
    t_surface = RHO * 0.25 * (G * G) / (omega_i * omega_j) * (a / (k_i + k_j)) * i1
    t_wl = -RHO * 0.25 * G * a * i2
    return {
        "surface": t_surface,
        "waterline": t_wl,
        "total": t_surface + t_wl,
    }


def bem_terms(mesh, wavenumbers, results, method="mls") -> dict:
    """BEM pressure and waterline terms (replicating quadratic_qtf internals)."""
    normals = _resolve_normals(mesh)
    areas = np.asarray(mesh.areas, dtype=float)
    grads = []
    elevations = []
    for res in results:
        grad = panel_surface_gradient(
            mesh, np.asarray(res.total_potential, dtype=np.complex128),
            method=method
        )
        grad = grad - np.einsum("pi,pi->p", grad, normals)[:, None] * normals
        grads.append(grad)
        elevations.append(
            waterline_elevations(
                mesh, res.total_potential,
                wavenumber=float(res.wavenumber), gravity=G,
            )
        )
    grads = np.asarray(grads)
    n_f = len(wavenumbers)
    pair_grad = np.einsum("ipk,jpk->pij", grads, np.conj(grads))
    pressure = (0.25 * RHO) * np.einsum(
        "pij,pk->ijk", pair_grad * areas[:, None, None], normals
    )
    lengths = elevations[0]["lengths"]
    wl_normals = elevations[0]["normals"]
    if lengths.size:
        zeta = np.asarray([e["elevation"] for e in elevations])
        pair_zeta = zeta[:, None, :] * np.conj(zeta)[None, :, :]
        waterline = -(0.25 * RHO * G) * np.einsum(
            "ije,ek->ijk", pair_zeta * lengths[None, None, :], wl_normals
        )
    else:
        waterline = np.zeros((n_f, n_f, 3), dtype=np.complex128)
    return {"pressure": pressure, "waterline": waterline}


def run_level(level, ka_grid, *, cache=None, verbose=True, method="mls", ka_grid_name="main") -> dict:
    """Run one mesh level on one ka grid; grade every pair + I1/I2 split."""
    n_theta, n_z = LEVELS[level]
    ka = np.asarray(ka_grid, dtype=float)
    a = RADIUS
    depth = float(DEPTH_FACTOR) / (ka.min() / a)
    mesh = bottom_mounted_cylinder_mesh(a, depth, n_theta=n_theta, n_z=n_z)
    t0 = time.time()
    results = [
        _diffraction(mesh, float(x) / a, cache=cache, tag=f"{level}_{ka_grid_name}")
        for x in ka
    ]
    bem = bem_terms(mesh, ka / a, results, method=method)
    elapsed = time.time() - t0
    pairs = []
    for i in range(ka.size):
        for j in range(ka.size):
            cf = closed_form_terms(ka[i], ka[j])
            bp = complex(bem["pressure"][i, j, 0])
            bw = complex(bem["waterline"][i, j, 0])
            tot = bp + bw
            pairs.append(
                {
                    "i": int(i), "j": int(j),
                    "ka_i": float(ka[i]), "ka_j": float(ka[j]),
                    "diagonal": bool(i == j),
                    "bem_pressure": [bp.real, bp.imag],
                    "bem_waterline": [bw.real, bw.imag],
                    "bem_total": [tot.real, tot.imag],
                    "bem_abs": abs(tot),
                    "ref_surface": [cf["surface"].real, cf["surface"].imag],
                    "ref_waterline": [cf["waterline"].real, cf["waterline"].imag],
                    "ref_total": [cf["total"].real, cf["total"].imag],
                    "ref_abs": abs(cf["total"]),
                    "abs_error": float(abs(abs(tot) - abs(cf["total"])) / abs(cf["total"])),
                    "real_error": float(abs(tot.real - cf["total"].real) / abs(cf["total"])),
                    "imag_error": float(abs(tot.imag - cf["total"].imag) / max(abs(cf["total"].imag), 1e-30)),
                    "surface_error": float(abs(bp - cf["surface"]) / abs(cf["surface"])),
                    "waterline_error": float(abs(bw - cf["waterline"]) / abs(cf["waterline"])),
                }
            )
    off = [p["abs_error"] for p in pairs if not p["diagonal"]]
    diag = [p["abs_error"] for p in pairs if p["diagonal"]]
    if verbose:
        for p in pairs:
            if not p["diagonal"]:
                print(
                    f"  [{level}] ({p['i']},{p['j']}) ka=({p['ka_i']:.2f},{p['ka_j']:.2f}) "
                    f"bem={p['bem_abs']:.4e} ref={p['ref_abs']:.4e} "
                    f"err={p['abs_error']:.2%} surf={p['surface_error']:.2%} wl={p['waterline_error']:.2%}",
                    flush=True,
                )
    return {
        "level": level,
        "method": method,
        "n_theta": int(n_theta),
        "n_z": int(n_z),
        "panels": int(mesh.panel_count),
        "depth": depth,
        "ka": ka.tolist(),
        "solve_seconds_total": elapsed,
        "pairs": pairs,
        "offdiagonal_max_error": float(np.max(off)) if off else 0.0,
        "offdiagonal_median_error": float(np.median(off)) if off else 0.0,
        "diagonal_max_error": float(np.max(diag)) if diag else 0.0,
        "diagonal_median_error": float(np.median(diag)) if diag else 0.0,
        "offdiag_surface_median_error": float(np.median([p["surface_error"] for p in pairs if not p["diagonal"]])) if off else 0.0,
        "offdiag_waterline_median_error": float(np.median([p["waterline_error"] for p in pairs if not p["diagonal"]])) if off else 0.0,
    }


def grade_monotone(levels: list[dict]) -> dict:
    """C2: does the off-diagonal error decrease monotonically with panels?"""
    panels = [l["panels"] for l in levels]
    series = []
    for p0 in levels[0]["pairs"]:
        if p0["diagonal"]:
            continue
        key = (p0["i"], p0["j"])
        errs = [
            next(q["abs_error"] for q in l["pairs"] if (q["i"], q["j"]) == key)
            for l in levels
        ]
        series.append({"pair": list(key), "errors": errs})
    # monotone: every step must decrease (allow 1e-6 noise floor)
    monotone = all(
        s["errors"][k + 1] < s["errors"][k] - 1e-6
        for s in series for k in range(len(s["errors"]) - 1)
    )
    # overall trend: last vs first
    first = np.median([s["errors"][0] for s in series])
    last = np.median([s["errors"][-1] for s in series])
    return {
        "panels": panels,
        "series": series,
        "monotone_decrease": bool(monotone),
        "median_first": float(first),
        "median_last": float(last),
        "median_delta": float(last - first),
        "verdict": "discrete_convergence_pathology" if monotone else "implementation_defect",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="benchmarks/qtf_drift_round2/results.json")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--levels", nargs="+", default=["coarse", "medium", "r2a", "r2b", "r2c"])
    parser.add_argument("--ka-grid", default="main")
    parser.add_argument("--method", default="mls", choices=["mls", "nodal"])
    args = parser.parse_args(argv)

    ka_grid = KA_GRIDS[args.ka_grid]
    levels = []
    for level in args.levels:
        print(f"level {level} on {args.ka_grid}", flush=True)
        levels.append(run_level(level, ka_grid, cache=args.cache, method=args.method, ka_grid_name=args.ka_grid))
    verdict = grade_monotone(levels)
    study = {
        "case": "BEM-QTF-DRIFT",
        "round": 2,
        "mission": "m30220",
        "radius": RADIUS,
        "density": RHO,
        "gravity": G,
        "depth_factor": DEPTH_FACTOR,
        "ka_grid": list(ka_grid),
        "ka_grid_name": args.ka_grid,
        "levels": levels,
        "monotone": verdict,
        "tolerance": {"G5_bem_vs_closed_form": 0.10, "note": "unchanged from m30071"},
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(study, indent=2, sort_keys=True))
    print(f"wrote {out}", flush=True)
    print(f"verdict: {verdict['verdict']} (median {verdict['median_first']:.2%} -> {verdict['median_last']:.2%})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
