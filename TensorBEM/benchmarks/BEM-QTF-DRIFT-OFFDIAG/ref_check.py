#!/usr/bin/env python3
"""Independent re-derivation of the BEM-QTF-DRIFT-OFFDIAG reference values.

Three checks, none of which shares code with
``tensorbem.cylinder_qtf.pair_integrals``:

1. ``mpmath`` 30-digit route that integrates the second-order near-field
   assembly *directly over the wetted cylinder wall* in (theta, z) -- i.e. it
   does not use the analytic depth integral ``Int exp((k_i+k_j) z) dz`` nor the
   azimuthal reduction that ``pair_integrals`` relies on:

       T_xx(i, j) = (rho/4) Int_S grad(phi_i).grad(phi_j)* n_x dS
                    - (rho/4) g Int_WL zeta_i zeta_j* n_x dl

   with ``phi_hat = (g A / omega) exp(k z) psi(theta)`` (unit amplitude), the
   MacCamy-Fuchs first-order diffraction field and ``zeta_hat = i omega phi_hat
   / g`` on ``z = 0``.  Reported per unit density.
2. Convergence of the closed-form reference in ``m_max`` and in the azimuthal
   quadrature ``n_theta``.
3. Diagonal identity: ``pair_integrals(x, x).qtf_surge`` must collapse onto the
   independent ``tensorbem.cylinder_drift.near_field_cylinder_drift(x)``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if str(TENSORBEM_SRC) not in sys.path:
    sys.path.insert(0, str(TENSORBEM_SRC))

from tensorbem.cylinder_drift import near_field_cylinder_drift  # noqa: E402
from tensorbem.cylinder_qtf import pair_integrals  # noqa: E402

mp.mp.dps = 30


def _mp_modes(x_mp, m_max: int):
    """MF coefficients ``A_m`` and wall values ``c_m = i^m J_m + A_m H_m`` (m=-M..M)."""
    x = mp.mpf(x_mp)
    coeffs = {}
    for m in range(-m_max, m_max + 1):
        jm = mp.besselj(m, x)
        jpm = mp.mpf("0.5") * (mp.besselj(m - 1, x) - mp.besselj(m + 1, x))
        hm = mp.mpc(mp.besselj(m, x), mp.bessely(m, x))
        hpm = mp.mpc(
            mp.mpf("0.5") * (mp.besselj(m - 1, x) - mp.besselj(m + 1, x)),
            mp.mpf("0.5") * (mp.bessely(m - 1, x) - mp.bessely(m + 1, x)),
        )
        am = -(mp.j) ** m * jpm / hpm
        coeffs[m] = (mp.j) ** m * jm + am * hm
    return coeffs


def _wall_psi(coeffs, theta):
    total = mp.mpc(0)
    for m, cm in coeffs.items():
        total += cm * mp.exp(mp.mpc(0, m) * theta)
    return total


def _wall_dtheta(coeffs, theta):
    total = mp.mpc(0)
    for m, cm in coeffs.items():
        total += mp.mpc(0, m) * cm * mp.exp(mp.mpc(0, m) * theta)
    return total


def independent_qtf_abs(ka_i: float, ka_j: float, *, radius: float, gravity: float,
                        m_max: int = 14, n_theta_gl: int = 96) -> float:
    """|T_xx| by direct (theta, z) integration of the near-field assembly."""
    a = mp.mpf(radius)
    g = mp.mpf(gravity)
    x_i, x_j = mp.mpf(ka_i), mp.mpf(ka_j)
    k_i, k_j = x_i / a, x_j / a
    w_i, w_j = mp.sqrt(g * k_i), mp.sqrt(g * k_j)
    ci, cj = _mp_modes(x_i, m_max), _mp_modes(x_j, m_max)

    # Gauss-Gauss nodes: theta in [0, 2pi] and z in [-Z, 0], Z = 60/(k_i+k_j) so
    # exp((k_i+k_j) z) < exp(-60) at the truncation boundary.
    nz = 96
    Z = mp.mpf(60) / (k_i + k_j)
    xs, ws = mp.gauss_quadrature(n_theta_gl, "legendre")
    zs, wz = mp.gauss_quadrature(nz, "legendre")
    xs = [xs[i] for i in range(len(xs))]
    ws = [ws[i] for i in range(len(ws))]
    zs = [zs[i] for i in range(len(zs))]
    wz = [wz[i] for i in range(len(wz))]
    thetas = [mp.pi * (x + 1) for x in xs]
    wthetas = [mp.pi * w for w in ws]
    zvals = [-Z * (x + 1) / 2 for x in zs]
    wzs = [Z / 2 * w for w in wz]

    surface = mp.mpc(0)
    waterline = mp.mpc(0)
    e = mp.mpf(gravity) ** 2 / (w_i * w_j)
    for theta, wt in zip(thetas, wthetas):
        psi_i = _wall_psi(ci, theta)
        psi_j = _wall_psi(cj, theta)
        dt_i = _wall_dtheta(ci, theta) / a
        dt_j = _wall_dtheta(cj, theta) / a
        n_x = mp.cos(theta)
        # depth integral done numerically (independent of the closed-form 1/(k_i+k_j))
        zsum = mp.mpc(0)
        for z, wzv in zip(zvals, wzs):
            ez = mp.exp((k_i + k_j) * z)
            zsum += wzv * ez * (k_i * k_j * psi_i * mp.conj(psi_j) + dt_i * mp.conj(dt_j))
        surface += wt * n_x * a * e * zsum
        # waterline elevation zeta_hat = i omega phi_hat / g = i psi at z = 0
        waterline += wt * n_x * a * (psi_i * mp.conj(psi_j))

    t = mp.mpf("0.25") * surface - mp.mpf("0.25") * g * waterline
    return float(abs(t))


def main() -> int:
    case_path = Path(__file__).parent / "case.json"
    case = json.loads(case_path.read_text())
    p = case["params"]
    radius, gravity = p["radius_m"], p["g_m_s2"]
    m_max, n_theta_ref = p["m_max"], p["n_theta_ref"]
    pairs = [tuple(x) for x in p["ka_pairs"]]

    out = {"pairs": {}, "m_max_convergence": {}, "n_theta_convergence": {},
           "diagonal_identity": {}, "design_value_audit": {}}

    print("== independent mpmath (theta,z) integration vs pair_integrals ==")
    for ka_i, ka_j in pairs:
        key = f"{ka_i},{ka_j}"
        pair = pair_integrals(ka_i, ka_j, radius=radius, gravity=gravity,
                              n_theta=n_theta_ref, m_max=m_max)
        ref = math.hypot(pair.qtf_surge, pair.qtf_surge_imag)
        ind = independent_qtf_abs(ka_i, ka_j, radius=radius, gravity=gravity, m_max=m_max)
        rel = abs(ind - ref) / abs(ref)
        out["pairs"][key] = {
            "pair_integrals_abs": ref,
            "independent_mpmath_abs": ind,
            "rel_diff": rel,
            "re": pair.qtf_surge,
            "im": pair.qtf_surge_imag,
        }
        print(f"  ka=({ka_i},{ka_j}): pair_integrals={ref:.15f} independent={ind:.15f} rel_diff={rel:.2e}")

    print("== m_max convergence (n_theta=512) ==")
    for ka_i, ka_j in pairs:
        key = f"{ka_i},{ka_j}"
        vals = {}
        for mm in (8, 12, 14, 18, 22):
            pr = pair_integrals(ka_i, ka_j, radius=radius, gravity=gravity,
                                n_theta=n_theta_ref, m_max=mm)
            vals[str(mm)] = math.hypot(pr.qtf_surge, pr.qtf_surge_imag)
        base = vals["22"]
        spread = max(abs(v - base) / abs(base) for v in vals.values())
        out["m_max_convergence"][key] = {"values": vals, "max_rel_spread_vs_m22": spread}
        print(f"  ka=({ka_i},{ka_j}): m14={vals['14']:.15f} m22={base:.15f} spread={spread:.2e}")

    print("== n_theta quadrature convergence (m_max=14) ==")
    for ka_i, ka_j in pairs:
        key = f"{ka_i},{ka_j}"
        vals = {}
        for nt in (128, 256, 512, 1024):
            pr = pair_integrals(ka_i, ka_j, radius=radius, gravity=gravity,
                                n_theta=nt, m_max=m_max)
            vals[str(nt)] = math.hypot(pr.qtf_surge, pr.qtf_surge_imag)
        spread = max(abs(v - vals["1024"]) / abs(vals["1024"]) for v in vals.values())
        out["n_theta_convergence"][key] = {"values": vals, "max_rel_spread_vs_1024": spread}
        print(f"  ka=({ka_i},{ka_j}): n512={vals['512']:.15f} n1024={vals['1024']:.15f} spread={spread:.2e}")

    print("== diagonal identity: pair_integrals(x,x) vs near_field_cylinder_drift(x) ==")
    for ka in sorted({k for pr in pairs for k in pr}):
        pr = pair_integrals(ka, ka, radius=radius, gravity=gravity,
                            n_theta=n_theta_ref, m_max=m_max)
        nf = near_field_cylinder_drift(ka, radius=radius, density=1.0, gravity=gravity,
                                       n_theta=720, m_max=m_max)
        rel = abs(pr.qtf_surge - nf["mean_drift_force_x"]) / abs(nf["mean_drift_force_x"])
        out["diagonal_identity"][str(ka)] = {
            "pair_integrals_qtf_surge": pr.qtf_surge,
            "near_field_cylinder_drift": nf["mean_drift_force_x"],
            "rel_diff": rel,
        }
        print(f"  ka={ka}: pair={pr.qtf_surge:.15f} near_field={nf['mean_drift_force_x']:.15f} rel={rel:.2e}")

    print("== design (casespec) value audit ==")
    for entry, (ka_i, ka_j) in zip(case["ref"], pairs):
        key = f"{ka_i},{ka_j}"
        if "design_value" in entry:
            verified = out["pairs"][key]["pair_integrals_abs"]
            rel = abs(entry["design_value"] - verified) / abs(verified)
            out["design_value_audit"][key] = {
                "design_value": entry["design_value"],
                "verified_value": verified,
                "rel_diff": rel,
            }
            print(f"  ka=({ka_i},{ka_j}): design={entry['design_value']:.15f} "
                  f"verified={verified:.15f} rel_diff={rel:.3f}")

    out["all_checks_ok"] = bool(
        max(v["rel_diff"] for v in out["pairs"].values()) < 1e-12
        and max(v["max_rel_spread_vs_m22"] for v in out["m_max_convergence"].values()) < 1e-10
        and max(v["max_rel_spread_vs_1024"] for v in out["n_theta_convergence"].values()) < 1e-12
        and max(v["rel_diff"] for v in out["diagonal_identity"].values()) < 1e-12
    )
    print(f"all_checks_ok={out['all_checks_ok']}")

    # keep only the JSON-serialisable summary (mpmath values already floats)
    path = Path(__file__).parent / "ref_check.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")
    return 0 if out["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
