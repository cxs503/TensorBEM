"""m30465 INDEPENDENT re-review cross-check (written from scratch).

Independence: the single-layer potential is integrated with a 1-D
Gauss-Legendre rule in u=cos(theta) that I derive here (azimuthal symmetry
about the z-axis probe), using the EXACT analytic constant densities
(sigma_in=2.0, sigma_out=-0.5) derived from first principles -- no tensorbem
quadrature, no BEM solve in the potential evaluation.
"""
import sys, math
import numpy as np
ROOT = "/root/tp-agent/work/m30465"
sys.path.insert(0, ROOT + "/src")
from tensorbem.geometry3d import icosphere
from tensorbem.spherical_panels3d import assemble_single_layer_spherical
from tensorbem.kernels3d import duffy_quadrature_batch, fundamental_solution_3d
from tensorbem.spherical_panels3d import spherical_panel_centroids, spherical_panel_quadrature

a, b, V0 = 1.0, 2.0, 1.0
sub = 3
inner = icosphere(sub, radius=a); outer = icosphere(sub, radius=b)
n_a, n_b = inner.panel_count, outer.panel_count

# ---- exact analytic constant densities (first principles) ----
# gap potential phi(r)=sigma_in*a^2/r + sigma_out*b ; phi(a)=V0, phi(b)=0
sig_in  = V0*b/(a*(b-a))            # = 2.0
sig_out = -sig_in*a*a/(b*b)         # = -0.5
print(f"exact densities: sigma_in={sig_in}  sigma_out={sig_out}")

# ---- (A) BEM solve recovers the exact constant density? ----
S_aa = assemble_single_layer_spherical(inner, a)
S_bb = assemble_single_layer_spherical(outer, b)
fa = inner.vertices[inner.faces]; fb = outer.vertices[outer.faces]
ca = spherical_panel_centroids(fa[:,0],fa[:,1],fa[:,2],a)
cb = spherical_panel_centroids(fb[:,0],fb[:,1],fb[:,2],b)
qa,wa = spherical_panel_quadrature(fa[:,0],fa[:,1],fa[:,2],a,order=8)
qb,wb = spherical_panel_quadrature(fb[:,0],fb[:,1],fb[:,2],b,order=8)
S_ab=np.empty((n_a,n_b)); S_ba=np.empty((n_b,n_a))
for i in range(n_a):
    r=np.linalg.norm(ca[i][None,None,:]-qb,axis=2); S_ab[i]=np.sum(fundamental_solution_3d(r)*wb,axis=1)
for i in range(n_b):
    r=np.linalg.norm(cb[i][None,None,:]-qa,axis=2); S_ba[i]=np.sum(fundamental_solution_3d(r)*wa,axis=1)
S=np.block([[S_aa,S_ab],[S_ba,S_bb]])
phi=np.concatenate([np.full(n_a,V0),np.zeros(n_b)])
sigma=np.linalg.solve(S,phi); sa,sb=sigma[:n_a],sigma[n_a:]
print(f"[A] BEM sigma_in  mean={sa.mean():.12f} exact={sig_in}  rel={abs(sa.mean()-sig_in)/sig_in:.3e}  spread={sa.max()-sa.min():.3e}")
print(f"    BEM sigma_out mean={sb.mean():.12f} exact={sig_out}  rel={abs(sb.mean()-sig_out)/abs(sig_out):.3e}  spread={sb.max()-sb.min():.3e}")

# ---- (B) row-sum invariant S@1 = R (closed surface, unit density) ----
print(f"[B] row-sum inner maxdev={np.abs(S_aa.sum(axis=1)-a).max():.3e} (want a={a})")
print(f"    row-sum outer maxdev={np.abs(S_bb.sum(axis=1)-b).max():.3e} (want b={b})")

# ---- (C) fully independent 1-D GL single-layer potential at gap points ----
# phi(r) = sigma_in * (1/4pi) * 2pi a^2 * int_{-1}^{1} du/sqrt(r^2+a^2-2 r a u)
#        + sigma_out * (1/4pi) * 2pi b^2 * int_{-1}^{1} du/sqrt(r^2+b^2-2 r b u)
def shell_integral(r, R, n=200):
    # 1-D Gauss-Legendre on u in [-1,1] of 1/sqrt(r^2+R^2-2 r R u)
    xg, wg = np.polynomial.legendre.leggauss(n)
    val = np.sum(wg / np.sqrt(r*r + R*R - 2.0*r*R*xg))
    return 2.0*math.pi*R*R*val/(4.0*math.pi)   # = R^2 * int ...
def phi_indep(r):
    return sig_in*shell_integral(r,a) + sig_out*shell_integral(r,b)
def exact_V(r): return V0*a*(b/r-1.0)/(b-a)
print("[C] independent 1-D GL single-layer potential (exact density, my quadrature):")
for r in (1.05,1.25,1.5,1.75,1.95):
    v=phi_indep(r); e=exact_V(r)
    print(f"    r={r}: indep={v:.12f}  exact={e:.12f}  rel={abs(v-e)/abs(e):.3e}")
# compare to the BEM mid-gap value from the re-run
bem_mid=0.333333334506718
print(f"    BEM mid-gap (re-run)={bem_mid:.12f}  vs indep(1.5)={phi_indep(1.5):.12f}  rel={abs(bem_mid-phi_indep(1.5))/abs(phi_indep(1.5)):.3e}")
