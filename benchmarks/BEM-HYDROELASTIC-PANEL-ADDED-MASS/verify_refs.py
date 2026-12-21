"""Independent reference verification for BEM-HYDROELASTIC-PANEL-ADDED-MASS (m33682 R2).

Method: quasi-Monte Carlo (Sobol) on the ORIGINAL 4-fold integral
    I_rect = int_R int_R dA dA' / |r - r'|
with multiple random shifts to estimate the statistical error. This is
independent of tensorbem.hydroelastic.rectangle_self_integral (which uses an
analytic 1-D reduction). Also checks the circular-piston closed form
I_disk = (16/3) pi a^4  (=> baffled added mass (8/3) rho a^3, Morse & Ingard).

Run:  python benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/verify_refs.py
"""
import json
import math
import os
import numpy as np

try:
    from scipy.stats.qmc import Sobol
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

rng = np.random.default_rng(20261221)


def qmc_mean(f, n, shifts=8, **kw):
    """Mean of f over [0,1]^d via Sobol with `shifts` random shifts."""
    d = kw.pop("d")
    vals = []
    for s in range(shifts):
        if HAVE_SCIPY:
            pts = Sobol(d=d, scramble=True, seed=s).random(n)
        else:
            pts = rng.random((n, d))
        vals.append(np.mean(f(pts, **kw)))
    v = np.array(vals)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v))


def rect_integrand(pts, a, b):
    # r, r' uniform on [0,a]x[0,b]
    x, y, xp, yp = pts[:, 0] * a, pts[:, 1] * b, pts[:, 2] * a, pts[:, 3] * b
    return 1.0 / np.sqrt((x - xp) ** 2 + (y - yp) ** 2)


def disk_integrand(pts, a):
    th1, r1, th2, r2 = (
        pts[:, 0] * 2 * math.pi, np.sqrt(pts[:, 1]) * a,
        pts[:, 2] * 2 * math.pi, np.sqrt(pts[:, 3]) * a,
    )
    x, y = r1 * np.cos(th1), r1 * np.sin(th1)
    xp, yp = r2 * np.cos(th2), r2 * np.sin(th2)
    return 1.0 / np.sqrt((x - xp) ** 2 + (y - yp) ** 2)


def main() -> int:
    a, b, rho = 1.0, 0.6, 1025.0
    n = 2 ** 18

    m_rect, se_rect = qmc_mean(rect_integrand, n, a=a, b=b, d=4)
    I_rect = (a * b) ** 2 * m_rect
    A_rect = rho / (2 * math.pi) * I_rect

    m_disk, se_disk = qmc_mean(disk_integrand, n, a=1.0, d=4)
    I_disk = (math.pi * 1.0 ** 2) ** 2 * m_disk
    I_disk_exact = 16.0 / 3.0 * math.pi * 1.0 ** 4
    A_disk = rho / (2 * math.pi) * I_disk
    A_disk_exact = 8.0 / 3.0 * rho * 1.0 ** 3

    print(f"scipy Sobol: {HAVE_SCIPY}, n={n}, shifts=8")
    print(f"I_rect  QMC = {I_rect:.9f}  +/- {se_rect * (a * b) ** 2:.2e}")
    print(f"  spec  I_rect = 1.360243478719928  -> rel diff "
          f"{abs(I_rect - 1.360243478719928) / 1.360243478719928:.2e}")
    print(f"A_rect  QMC = {A_rect:.9f} kg   (spec 221.9017102829617, rel diff "
          f"{abs(A_rect - 221.9017102829617) / 221.9017102829617:.2e})")
    print(f"I_disk  QMC = {I_disk:.9f}  exact (16/3)pi = {I_disk_exact:.9f}  "
          f"rel diff {abs(I_disk - I_disk_exact) / I_disk_exact:.2e}")
    print(f"A_disk  QMC = {A_disk:.4f} kg  exact (8/3)rho a^3 = {A_disk_exact:.4f} kg  "
          f"rel diff {abs(A_disk - A_disk_exact) / A_disk_exact:.2e}")

    # dry modes: omega_mn = sqrt(D/m'') * [(m pi/a)^2 + (n pi/b)^2]
    E, nu, h, rho_p = 210e9, 0.3, 0.01, 7850.0
    D = E * h ** 3 / (12 * (1 - nu ** 2))
    m2 = rho_p * h
    for (m, nmode), ref in (((1, 1), 583.5789963964897), ((2, 1), 1047.00937588782)):
        w = math.sqrt(D / m2) * ((m * math.pi / a) ** 2 + (nmode * math.pi / b) ** 2)
        print(f"omega_{m}{nmode} = {w:.9f}  ref {ref:.9f}  "
              f"rel diff {abs(w - ref) / ref:.2e}")
    print(f"D = {D:.6f} N m (spec 19230.769230769234), m'' = {m2} kg/m2 (spec 78.5)")
    out = {
        "n": n, "shifts": 8, "scipy_sobol": HAVE_SCIPY,
        "I_rect_qmc": I_rect, "I_rect_qmc_se": se_rect * (a * b) ** 2,
        "I_rect_spec": 1.360243478719928,
        "A_rect_qmc_kg": A_rect, "A_rect_spec_kg": 221.9017102829617,
        "I_disk_qmc": I_disk, "I_disk_exact": I_disk_exact,
        "A_disk_qmc_kg": A_disk, "A_disk_exact_kg": A_disk_exact,
        "D_Nm": D, "mass_per_area_kg_m2": m2,
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_refs.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"verify_refs.json written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
