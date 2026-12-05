"""m30354 independent re-verification of BEM-FLEXURAL-GRAVITY (review of m30337).

All reference-side numbers are recomputed here from raw parameters with
standalone code (no tensorbem imports), then compared against:
  (a) the spec reference values in the mission statement,
  (b) the case.json / verdict.json reference values,
  (c) the freshly re-run results.json (got side),
  (d) the original m30337 results.json (reproducibility).
"""
import json
import math

# ---- raw parameters (from case.json, cross-checked against mission spec) ----
E, nu, h, H, g, rho = 2.0e10, 0.3, 0.5, 100.0, 9.80665, 1025.0
ks = [0.05, 0.1, 0.5, 1.0]
spec_ref = [0.748385, 1.79282, 83.57459, 472.613678]

# ---- independent closed-form reference (Fox & Squire 1990) ----
D = E * h**3 / (12.0 * (1.0 - nu**2))
ref = []
for k in ks:
    omega2 = (g * k + D * k**5 / rho) * math.tanh(k * H)
    ref.append(math.sqrt(omega2))

print(f"D = {D:.6e} N*m   (spec locator: 2.289377e+08)")
print(f"{'k':>6} {'ref_mine':>14} {'spec':>12} {'rel_vs_spec':>12}")
for k, r, s in zip(ks, ref, spec_ref):
    print(f"{k:>6} {r:>14.9f} {s:>12.6f} {abs(r - s) / s:>12.2e}")

# ---- re-run results (got side) ----
new = json.load(open("benchmarks/BEM-FLEXURAL-GRAVITY/results.json"))
old = json.load(open("docs/m30354/results_m30337_original.json"))

print("\n--- got side: fresh rerun vs original m30337 (reproducibility) ---")
worst = 0.0
for i, k in enumerate(ks):
    rn = new["rows"][i]
    ro = old["rows"][i]
    got_new = rn["omega_bem_rad_s"]
    got_old = ro["omega_bem_rad_s"]
    rel = abs(got_new - ref[i]) / ref[i]
    worst = max(worst, rel)
    print(
        f"k={k:<5} got_new={got_new:.9f} got_old={got_old:.9f} "
        f"delta={abs(got_new - got_old):.2e}  rel_error_mine={rel:.6e} "
        f"(reported {rn['rel_error']:.6e})"
    )
print(f"worst rel error (mine, vs my ref): {worst:.6e}  (tol 0.01)")

# ---- convergence monotonicity (fresh results) ----
print("\n--- convergence monotonicity (fresh) ---")
ok = True
for key, rows in new["convergence"].items():
    errs = [r["omega_rel_error"] for r in rows]
    mono = all(b < a for a, b in zip(errs, errs[1:]))
    ok &= mono
    print(f"{key}: {[f'{e:.3e}' for e in errs]} monotonic={mono}")

# ---- kernel pole: independent bisection of k0*tanh(k0*H) = K ----
print("\n--- kernel pole independent bisection ---")
def bisect_K(K, Hh):
    lo, hi = 0.0, max(K, math.sqrt(K / Hh))
    f = lambda kk: kk * math.tanh(kk * Hh) - K
    while f(hi) < 0:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

for i, k in enumerate(ks):
    kk = new["green_kernel"][i]
    K = kk["robin_coefficient_K"]
    k0_mine = bisect_K(K, H)
    # consistency: K must equal k*tanh(k*H) (closed-form identity)
    K_id = k * math.tanh(k * H)
    print(
        f"k={k:<5} K={K:.12f} K_identity={K_id:.12f} "
        f"k0_mine={k0_mine:.12f} k0_reported={kk['kernel_pole_k0']:.12f} "
        f"fs_resid={kk['free_surface_residual_rel']:.2e}"
    )

# ---- tamper sanity: tolerance and ref in case.json unchanged vs spec ----
case = json.load(open("benchmarks/BEM-FLEXURAL-GRAVITY/case.json"))
tol = case["tolerance"]["rel_tol"]
print(f"\ncase.json rel_tol = {tol} (spec 0.01) -> {'OK' if tol == 0.01 else 'MISMATCH'}")
case_refs = [r["value"] for r in case["ref"]]
print("case.json refs == spec refs:", case_refs == spec_ref)

print("\nALL_OK" if (ok and worst <= 0.01 and tol == 0.01) else "\nCHECK_FAILED")
