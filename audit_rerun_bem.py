"""INDEPENDENT BEM re-run + far-field cross-check for BEM-2D-ACOUSTIC-CYL (m30443).

Pipeline under review:
  1. solve_helmholtz_diffraction  -> scattered boundary potential
  2. far_field_pressure           -> p_s/p0 at far-field targets

We verify against an INDEPENDENT Hankel reference (full/even expansion,
Neumann residual = 0, verified in audit_independent_ref.py).

Far-field is computed TWO independent ways:
  A) repo's far_field_pressure
  B) our own single-layer + double-layer integrals (independent kernels)
Both must agree with the independent reference.
"""
import sys, time, math
import numpy as np
from scipy.special import jv, jvp, yv, yvp, hankel1

sys.path.insert(0, "src")
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import solve_helmholtz_diffraction
from tensorbem.helmholtz import assemble_helmholtz_double_layer, assemble_helmholtz_single_layer

a = 0.1
ka = 1.0
k = ka / a
PANELS = 1024
PNODES = 12
ANGLES = np.array([0.0, math.pi / 2.0, math.pi])
R_FAR = 10.0 * a

# ---------- independent Hankel reference (full/even) ----------
def A(n):
    return (-1j**n) * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka))
def H(n, kr):
    return jv(n, kr) + 1j * yv(n, kr)
def ref_full_even(theta):
    s = A(0) * H(0, k * R_FAR)
    for n in range(1, 60):
        s += 2.0 * A(n) * H(n, k * R_FAR) * math.cos(n * theta)
    return s

# ---------- independent far-field integrals (method B) ----------
def my_far_field(mesh, k, scattered, targets, pnodes):
    """p_s(x) = -int G_k dphiI/dn ds - int p_s dG_k/dn_y ds  (own kernels)."""
    from numpy.polynomial.legendre import leggauss
    nodes, weights = leggauss(pnodes)
    frac = 0.5 * (nodes + 1.0)
    starts = mesh.vertices
    vecs = mesh.vectors
    lengths = mesh.lengths
    normals = mesh.normals
    centers = mesh.centers
    direction = np.array([1.0, 0.0])  # incident along +x
    dphiI_dn = 1j * k * (normals @ direction) * np.exp(1j * k * (centers @ direction))
    out = np.zeros(len(targets), dtype=complex)
    for i, x in enumerate(targets):
        sl = 0.0j
        dl = 0.0j
        for p in range(len(starts)):
            qp = starts[p][None, :] + frac[:, None] * vecs[p][None, :]
            rvec = x[None, :] - qp
            r = np.linalg.norm(rvec, axis=1)
            kr = k * r
            h0 = hankel1(0, kr)
            h1 = hankel1(1, kr)
            G = 0.25j * h0
            # dG/dn_y = (i/4) k H1(kr) * ((x-y).n_y)/r
            dotn = rvec @ normals[p]
            dGdn = 0.25j * k * h1 * dotn / r
            w = 0.5 * lengths[p] * weights
            sl += np.sum(G * dphiI_dn[p] * w)
            dl += np.sum(dGdn * scattered[p] * w)
        out[i] = -sl - dl
    return out

def main():
    t0 = time.perf_counter()
    mesh = regular_polygon(PANELS, a)
    res = solve_helmholtz_diffraction(mesh, k, incident_angle=0.0,
                                      panel_nodes=PNODES, chief_points="auto")
    scattered = res.scattered_potential
    t_solve = time.perf_counter() - t0
    print(f"[solve] {PANELS} panels, wall={t_solve:.1f}s, "
          f"cond={res.condition_number:.3f}, "
          f"bnd_res={res.boundary_relative_residual:.2e}, "
          f"chief_res={res.chief_relative_residual:.2e}")

    targets = np.column_stack((R_FAR * np.cos(ANGLES), R_FAR * np.sin(ANGLES)))

    # Method A: repo far_field_pressure (re-implemented inline to match run.py)
    h_far = assemble_helmholtz_double_layer(mesh, k, targets=targets, panel_nodes=PNODES)
    s_far = assemble_helmholtz_single_layer(mesh, k, targets=targets, panel_nodes=PNODES)
    direction = np.array([1.0, 0.0])
    dphiI_dn = 1j * k * (mesh.normals @ direction) * np.exp(1j * k * (mesh.centers @ direction))
    ps_A = -s_far @ dphiI_dn - h_far @ scattered

    # Method B: my own integrals
    t1 = time.perf_counter()
    ps_B = my_far_field(mesh, k, scattered, targets, PNODES)
    t_my = time.perf_counter() - t1

    print(f"\n{'theta':>10} | {'|p_s| repo(A)':>14} | {'|p_s| mine(B)':>14} | "
          f"{'|p_s| ref(full/even)':>19} | {'relA':>8} | {'relB':>8}")
    print("-" * 90)
    worstA = worstB = 0.0
    for th, gA, gB in zip(ANGLES, ps_A, ps_B):
        r = ref_full_even(th)
        relA = abs(abs(gA) - abs(r)) / abs(r)
        relB = abs(abs(gB) - abs(r)) / abs(r)
        worstA = max(worstA, relA); worstB = max(worstB, relB)
        print(f"{th:10.4f} | {abs(gA):14.7f} | {abs(gB):14.7f} | "
              f"{abs(r):19.7f} | {relA:8.2e} | {relB:8.2e}")
    print("-" * 90)
    print(f"worst rel error  repo(A)={worstA:.3e}   mine(B)={worstB:.3e}   (tol 2e-2)")
    print(f"[my_far_field wall={t_my:.1f}s]")
    # also dump complex values for the record
    print("\ncomplex p_s (repo A):", [f"{v.real:.6e}{v.imag:+.6e}j" for v in ps_A])
    print("complex p_s (mine B):", [f"{v.real:.6e}{v.imag:+.6e}j" for v in ps_B])
    print("complex p_s (ref)   :", [f"{ref_full_even(t).real:.6e}{ref_full_even(t).imag:+.6e}j" for t in ANGLES])

if __name__ == "__main__":
    main()
