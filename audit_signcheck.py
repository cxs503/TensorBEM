"""Check the sign-flip: compare repo boundary solution vs independent reference
on the cylinder surface (r=a). Determines if the complex-phase sign flip is a
real bug or a convention artifact (|p_s| is unaffected either way)."""
import sys, math
import numpy as np
from scipy.special import jv, jvp, yv, yvp

sys.path.insert(0, "src")
from tensorbem.geometry import regular_polygon
from tensorbem.helmholtz import solve_helmholtz_diffraction

a = 0.1; ka = 1.0; k = ka / a
PANELS = 256  # enough to see the sign, cheap

def A(n):
    return (-1j**n) * jvp(n, ka) / (jvp(n, ka) + 1j * yvp(n, ka))
def H(n, kr):
    return jv(n, kr) + 1j * yv(n, kr)

mesh = regular_polygon(PANELS, a)
res = solve_helmholtz_diffraction(mesh, k, incident_angle=0.0, panel_nodes=12,
                                  chief_points="auto")
phi_total_repo = res.total_potential
phi_inc_repo = res.incident_potential
phi_s_repo = res.scattered_potential

# independent reference total field on the boundary (r=a)
centers = mesh.centers
r = np.linalg.norm(centers, axis=1)
theta = np.arctan2(centers[:, 1], centers[:, 0])
# p_I = exp(i k x)
pI_ref = np.exp(1j * k * centers[:, 0])
# p_s = A_0 H_0(ka) + 2 sum A_n H_n(ka) cos(n theta)
ps_ref = np.zeros(PANELS, dtype=complex)
for n in range(0, 60):
    if n == 0:
        ps_ref += A(0) * H(0, ka)
    else:
        ps_ref += 2.0 * A(n) * H(n, ka) * np.cos(n * theta)
ptot_ref = pI_ref + ps_ref

print("panel  |phi_tot repo|  |phi_tot ref|  ratio repo/ref")
for i in [0, PANELS//4, PANELS//2, 3*PANELS//4]:
    ratio = phi_total_repo[i] / ptot_ref[i]
    print(f"{i:5d}  {phi_total_repo[i].real:+.5e}{phi_total_repo[i].imag:+.5e}j   "
          f"{ptot_ref[i].real:+.5e}{ptot_ref[i].imag:+.5e}j   {ratio:.4f}")

print("\nscattered: repo vs ref (ratio should be ~1 or ~-1 if sign flip)")
for i in [0, PANELS//4, PANELS//2]:
    ratio = phi_s_repo[i] / ps_ref[i]
    print(f"panel {i:5d}: repo={phi_s_repo[i].real:+.5e}{phi_s_repo[i].imag:+.5e}j  "
          f"ref={ps_ref[i].real:+.5e}{ps_ref[i].imag:+.5e}j  ratio={ratio:.4f}")

# Check Neumann residual of the REPO total field on the boundary (should be ~0)
# d phi_total/dn at r=a: use the analytic reference to confirm the physics,
# and check the repo's boundary normal derivative via a radial finite difference
# of the far-field is overkill; instead check |phi_total repo| vs |phi_total ref|
print("\nmax |phi_total_repo| - |phi_total_ref| (magnitudes):",
      float(np.max(np.abs(np.abs(phi_total_repo) - np.abs(ptot_ref)))))
print("max |phi_s_repo| - |phi_s_ref| (magnitudes):",
      float(np.max(np.abs(np.abs(phi_s_repo) - np.abs(ps_ref)))))
