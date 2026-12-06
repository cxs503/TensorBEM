"""Generate the m30443 independent-review figure.

Panel 1: |p_s|/p0 vs theta (0..2pi) at r=10a:
   - BEM (angle_scan from results.json, independently reproduced)
   - INDEPENDENT full/even Hankel ref (correct, Neumann residual 0)
   - SPEC one-sided Hankel ref (wrong, Neumann residual O(1))
Panel 2: convergence of worst-of-3-angles rel error vs panel count (log-log).
"""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv, jvp, yv, yvp

HERE = "benchmarks/BEM-2D-ACOUSTIC-CYL"
res = json.load(open(f"{HERE}/results.json"))
a, ka, k = 0.1, 1.0, 10.0
R = 10.0 * a

def A(n): return (-1j**n)*jvp(n,ka)/(jvp(n,ka)+1j*yvp(n,ka))
def H(n,kr): return jv(n,kr)+1j*yv(n,kr)
def full_even(th):
    s = A(0)*H(0,k*R)
    for n in range(1,60): s += 2*A(n)*H(n,k*R)*math.cos(n*th)
    return abs(s)
def one_sided(th):
    s = 0.0j
    for n in range(0,60): s += A(n)*H(n,k*R)*np.exp(1j*n*th)
    return abs(s)

# BEM angle scan (verified)
scan = res["angle_scan_finest"]
th_bem = np.array([s["theta_rad"] for s in scan])
bem = np.array([s["abs_ps_bem"] for s in scan])

th = np.linspace(0, 2*math.pi, 361, endpoint=False)
ref_full = np.array([full_even(t) for t in th])
ref_spec = np.array([one_sided(t) for t in th])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(np.degrees(th), ref_full, "k-", lw=2, label="Exact full/even Hankel (correct)")
ax1.plot(np.degrees(th), ref_spec, "r--", lw=1.5, label="Spec one-sided Hankel (WRONG)")
ax1.plot(np.degrees(th_bem), bem, "bo", ms=5, label="TensorBEM (1024 panels)")
ax1.set_xlabel("theta [deg]"); ax1.set_ylabel("|p_s|/p0  (r=10a, ka=1)")
ax1.set_title("Far-field scattered pressure, rigid cylinder")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

ladder = res["ladder"]
panels = [l["panels"] for l in ladder]
worst = [l["worst_rel_error"] for l in ladder]
ax2.loglog(panels, worst, "gs-", lw=2, ms=6)
ax2.axhline(0.02, color="r", ls=":", label="tol 2e-2")
ax2.set_xlabel("panels"); ax2.set_ylabel("worst-of-3 rel error")
ax2.set_title("Convergence (order ~2)")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3, which="both")

fig.tight_layout()
out = f"{HERE}/fig_m30443_audit.png"
fig.savefig(out, dpi=110)
print("saved", out)
