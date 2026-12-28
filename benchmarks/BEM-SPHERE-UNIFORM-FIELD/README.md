# BEM-SPHERE-UNIFORM-FIELD

Conducting sphere in a uniform electric field: dipole moment / surface charge /
potential (exterior 3-D Laplace BEM vs l=1 closed form).

## Problem

Perfectly conducting sphere of radius a held neutral in a uniform far-field electric field E0 (exterior Laplace problem, phi -> -E0*z at infinity): induced dipole moment p, peak surface charge density sigma_max and surface potential from the 3-D Laplace BEM, graded against the exact l=1 (dipole) closed form.

The far field phi = -E0*z is imposed via the uniform-field particular solution
(phi_inc = -E0*z); the scattered potential satisfies the exterior Dirichlet
problem with boundary data phi_scat = E0*z on the sphere (conductor held at 0 V,
net charge zero). The BEM surface charge sigma = -eps*d(phi_tot)/dn is compared
against the exact l=1 (dipole) closed form.

## Parameters

| parameter | value | unit |
|---|---|---|
| sphere radius a | 0.1 | m |
| far-field E0 | 1000.0 | V/m |
| permittivity eps | 8.8541878128e-12 | F/m |
| geometry | conducting sphere in unbounded uniform field (net charge zero) | - |
| method | exterior 3-D Laplace BEM (tensorbem.solver3d), flat-faceted icosphere 80-5120 panels, far-field phi=-E0*z imposed via the uniform-field particular solution | - |

## Reference values (l=1 closed form)

| quantity | value | unit | source | locator |
|---|---|---|---|---|
| induced dipole moment p | 1.112650e-10 | C.m | Classical electrostatics; Jackson, Classical Electrodynamics, 3rd ed., Sec 11.1 (conducting sphere in uniform field) | p=4*pi*eps*E0*a^3, eps=8.8541878128e-12 F/m, E0=1000 V/m, a=0.1 m |
| peak surface charge density sigma_max | 2.656256e-08 | C/m^2 | Classical electrostatics; Jackson (3rd ed.) Sec 11.1 | sigma(theta)=3*eps*E0*cos(theta); sigma_max=3*eps*E0 at theta=0 |
| surface potential magnitude |phi_surf|_max | 1.000000e+02 | V | Classical electrostatics; Jackson (3rd ed.) Sec 11.1 | phi_surf(theta)=-E0*a*cos(theta); |phi|_max=E0*a=100 V at theta=0 (sphere is an equipotential at 0 V after the constant is fixed) |

## Tolerance

rel_tol = 0.02 on the max relative error of {dipole moment p, sigma_max}
(BEM vs l=1 closed form) at the finest icosphere.

## ref vs got (convergence ladder, this run)

| panels | p (C.m) | p ref | err p | p verdict | sigma_max (C/m^2) | sigma ref | err sigma | sigma verdict | wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| 80 | 9.198215e-11 | 1.112650e-10 | 17.3306% | FAIL | 2.395269e-08 | 2.656256e-08 | 9.8254% | FAIL | 0.1 |
| 320 | 1.059818e-10 | 1.112650e-10 | 4.7483% | FAIL | 2.610249e-08 | 2.656256e-08 | 1.7320% | PASS | 1.0 |
| 1280 | 1.099092e-10 | 1.112650e-10 | 1.2185% | PASS | 2.652146e-08 | 2.656256e-08 | 0.1548% | PASS | 15.8 |
| 5120 | 1.109234e-10 | 1.112650e-10 | 0.3070% | PASS | 2.659058e-08 | 2.656256e-08 | 0.1055% | PASS | 145.3 |

Finest mesh (5120 panels): p error 0.3070%,
sigma_max error 0.1055% -> acceptance
PASS
(tolerance 2%).

## Reproduce

```
PYTHONPATH=src python3 benchmarks/BEM-SPHERE-UNIFORM-FIELD/run.py --a 0.1 --E0 1000 --eps 8.8541878128e-12 --panels 80 320 1280 5120
```

Writes `results.json` (ladder, merged by panel count) and `result.json`
(TensorBench benchmark-result.schema.json record, finest mesh) into this
directory. `--report-only` re-derives `result.json` from `results.json`
without solving (used after merging a cluster-produced 5120-panel row).

## Runtime

Local wall time of this run: 80 panels 0.1 s,
320 panels 1.0 s,
1280 panels 15.8 s
(5120 panels on the cluster, see results.json `wall_seconds`).

## Figures

- `fig_convergence.png` - relative error of p and sigma_max vs panel count
  (log-log), with the 2% tolerance line.
- `fig_sigma_theta.png` - BEM surface charge density sigma(theta) vs the
  analytic 3*eps*E0*cos(theta) (1280-panel mesh; the 5120-panel
  row is aggregate-only in results.json).

## History / evidence

- `verdict.json` - R1 verdict (mission 32199, PASS at 1280 panels);
  `verdict_r1_m32199.json` is the byte-identical R1 record.
- `audit.json` - independent R1 recheck (mission 32287): PASS confirmed,
  reference values re-derived, tamper check clean, kernel REAL-ness verified
  (solver3d cross-validated against Capytaine/scikit-fem in
  docs/xval_laplace_sphere/REPORT.md).
- `result.json` - TensorBench schema-conformant record of the finest mesh.

## Limitations

- Flat-faceted icosphere: the sphere is approximated by planar triangles, so
  the geometry error decays only first order in panel size; the 2% tolerance
  is met at 1280 panels and the error keeps decreasing at 5120 panels.
- sigma_max is a max over panel-averaged densities; the true peak sits at the
  pole and is captured only to the panel-averaging accuracy.
- The surface-potential quantity |phi|_max = E0*a is the imposed Dirichlet
  magnitude (BC), not an independently solved field; the graded quantities are
  p and sigma_max.
- Non-blocking citation note (from audit.json): the case.json locator
  "Jackson 3rd ed., Sec 11.1" is a probable mis-locator (the standard
  conducting-sphere-in-uniform-field result is Sec 2.5); the cited values and
  formulas are correct standard electrostatics.
