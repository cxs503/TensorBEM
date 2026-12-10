"""m31302 探针：LOWKA 驱动 nu 约定假设检验（先算后写）。

假设 H1：LOWKA 驱动把 nu 写成 ka**2 是 bug；求解器约定 nu = k = ka/a（omega = sqrt(g*nu)）。
若 H1 成立，则在正确 nu 下 ka=0.2/0.5 的 A11/A33 应贴近 Hulme 多极级数
（且贴近已验证 band 案例 ka=0.2/0.5 的值），而不是现状的 10%/28.5% 误差。
"""
import json, math, sys, time
from pathlib import Path

REPO = Path("/root/tp-agent/work/m31302")
sys.path.insert(0, str(REPO / "src"))

import numpy as np
from tensorbem.free_surface_solver3d import assemble_free_surface_operators_3d, solve_radiation_3d
from tensorbem.geometry3d import hemisphere_hull_mesh
from tensorbem.analytic import hulme_hemisphere_radiation

R, RHO, G = 1.0, 1025.0, 9.80665
VOL = 2 * math.pi * R**3 / 3
NORM = RHO * VOL

rows = []
for ka in (0.05, 0.2, 0.5):
    mesh = hemisphere_hull_mesh(subdivisions=3, radius=R)  # 256 panels (fast probe)
    for nu_tag, nu in (("ka^2 (LOWKA as committed)", ka**2), ("ka/a (solver convention)", ka / R)):
        t0 = time.time()
        ops = assemble_free_surface_operators_3d(mesh, nu, chief_points="auto")
        rad = solve_radiation_3d(mesh, nu, modes=(0, 2), density=RHO, gravity=G, operators=ops)
        A11 = rad.added_mass[0, 0] / NORM
        A33 = rad.added_mass[1, 1] / NORM
        ref = hulme_hemisphere_radiation(ka, radius=R, amplitude=1.0, density=RHO, gravity=G,
                                         n_terms=144, quad_order=288)
        e11 = abs(A11 - ref.surge_added_mass_dimless) / abs(ref.surge_added_mass_dimless)
        e33 = abs(A33 - ref.heave_added_mass_dimless) / abs(ref.heave_added_mass_dimless)
        rows.append(dict(ka=ka, nu_tag=nu_tag, nu=nu, ka_eff=nu * R,
                         A11=A11, A33=A33,
                         ref_A11=ref.surge_added_mass_dimless, ref_A33=ref.heave_added_mass_dimless,
                         err_A11=e11, err_A33=e33,
                         cond=ops.condition_number, resid=rad.relative_residual,
                         wall=time.time() - t0))
        print(f"ka={ka:5g} nu_tag={nu_tag:28s} nu={nu:10.5g} ka_eff={nu*R:8.4g} "
              f"A11={A11:.6f} (ref {ref.surge_added_mass_dimless:.6f}, err {e11:7.3%}) "
              f"A33={A33:.6f} (ref {ref.heave_added_mass_dimless:.6f}, err {e33:7.3%}) "
              f"cond={ops.condition_number:.2f} resid={rad.relative_residual:.2e} t={time.time()-t0:.1f}s",
              flush=True)

Path(REPO / "scratch").mkdir(exist_ok=True)
json.dump(rows, open(REPO / "scratch" / "m31302_nu_probe.json", "w"), indent=2)
