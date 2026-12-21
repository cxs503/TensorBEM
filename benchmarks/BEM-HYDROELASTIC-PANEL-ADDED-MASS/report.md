# BEM-HYDROELASTIC-PANEL-ADDED-MASS — Round 2 (mission 33682)
## 1. Case and reference
A simply supported Kirchhoff plate (a = 1.0 m, b = 0.6 m, h = 10 mm, steel
E = 210 GPa, nu = 0.3, rho_p = 7850 kg/m^3) sits flush in an infinite rigid
baffle in contact with water (rho = 1025 kg/m^3). Verified quantities:
* uniform (piston) mode added mass, closed form
  A = rho/(2*pi) * int_R int_R dA dA' / |r-r'| (Lamb 1932; Fahy ch. 4),
  I_rect = 1.36024347871993 m^3, A = 221.90171028296 kg;
* dry simply-supported frequencies omega_mn = sqrt(D/m'') * [(m pi/a)^2 + (n pi/b)^2],
  omega_11 = 583.57899639649 rad/s, omega_21 = 1047.00937588782 rad/s.
Tolerance: worst relative error of the uniform added mass over the 16x10 and
32x20 meshes and of the two dry frequencies < 1%.
### Reference verification (this round, independent)
Before running the benchmark, all three references were re-verified by a
method independent of `tensorbem.hydroelastic.rectangle_self_integral`
(`verify_refs.py`, Sobol QMC on the original 4-fold integral, n = 2^18,
8 random shifts):
* I_rect QMC = 1.360154 +/- 1.20e-03 m^3 vs spec 1.36024347871993 (rel diff 6.5e-05,
  inside the QMC error bar); A QMC = 221.887 kg vs spec 221.90171028296 kg;
* circular-piston sanity check: QMC I_disk = 16.7703 vs exact (16/3) pi = 16.7552
  (rel diff 9.0e-04, inside the QMC error bar), i.e. the
  baffled-piston added mass (8/3) rho a^3 = 2733.33 kg is reproduced — the
  rho/(2*pi) prefactor is the physically correct one (the factor-2 variant
  443.8 kg from m33592 is wrong);
* dry modes recomputed from the Kirchhoff eigenvalue formula: exact match
  (rel diff 0.0) for both (1,1) and (2,1); D = 19230.769231 N m, m'' = 78.5 kg/m^2.
Conclusion: the specification references are correct and are used unchanged.
## 2. What this round did
Relayed the fixed benchmark state from mission 33680 (which restored the
rho/(2*pi) reference and the TensorBEM Galerkin BEM solver after the m33592
factor-2 reference tampering was caught in review m33674), then:
* re-verified all three references independently (above);
* re-ran the benchmark end-to-end (`run.py --levels 8x5,16x10,32x20`, ~4 s CPU);
* fixed the regression test that pinned the relayed mission id (it now checks
  consistency with the MISSION_ID declared in run.py instead).
## 3. Results (injected from results.json)
| quantity | reference | calculated | rel. error | < 1% |
|---|---|---|---|---|
| closed form A (kg) | 221.901710283 | 221.901710283 | 0.000e+00 | yes |
| BEM 8x5 (40 panels) (kg) | 221.901710283 | 221.848627580 | 2.392e-04 | yes |
| BEM 16x10 (160 panels) (kg) | 221.901710283 | 221.872655339 | 1.309e-04 | yes |
| BEM 32x20 (640 panels) (kg) | 221.901710283 | 221.886555182 | 6.830e-05 | yes |
| omega_11 (rad/s) | 583.578996396 | 583.578996396 | 1.948e-16 | yes |
| omega_21 (rad/s) | 1047.009375888 | 1047.009375888 | 4.343e-16 | yes |
Worst checked error (16x10, 32x20, dry frequencies): 1.309e-04 = 0.0131%.
## 4. Convergence and sensitivity
* BEM error decays monotonically with panel size: 2.39e-04 (h_y=0.12 m), 1.31e-04 (h_y=0.06 m), 6.83e-05 (h_y=0.03 m) — roughly a factor 2
  per halving of the panel size (O(h^2) kernel quadrature with exact self-panel);
* the dry frequencies are closed-form eigenvalues of the same module and match
  the references to machine precision (rel diff < 1e-15);
* the result is deterministic (pure quadrature, no randomness) and bitwise
  identical across repeated runs (checked by the regression test).
## 5. Limitations
The benchmark verifies the zero-frequency baffled-plate single-layer operator
and the dry plate eigenvalues; it does not exercise the free-surface / wave
terms (`wet_modes`, `modal_rao`). The `tensorbem.hydroelastic` module offers no
free-surface coupling in this case configuration.
## 6. Artifacts
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/run.py` (one-click repro)
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/case.json`
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/verify_refs.py` (independent reference check)
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/results.json`
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/verdict.json`
* `benchmarks/BEM-HYDROELASTIC-PANEL-ADDED-MASS/figures/*.png`
* `tests/test_benchmark_hydroelastic_panel_added_mass.py`
Verdict: **PASS**.
