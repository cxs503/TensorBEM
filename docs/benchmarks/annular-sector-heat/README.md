# Annular sector heat sources and interface traces

Three manufactured or quadrature-reference cases use the circular boundary-element formulation on 15, 32 and 64 panels per ring. All 69 absolute errors from solver commit `e036e6d8a94b4b5a00139a0283bb1f7456e5a816` reproduced the archived Academy values. Each regression uses a 1e−11 threshold in the reported physical unit. Heat rates are per unit axial length (W/m), fluxes are W/m² and temperatures are K. Run each command from the repository root with NumPy, SciPy and pytest installed. These cases cover smooth manufactured data on concentric circles.

## Offgrid contact

The two material layers have radii 0.45/0.65/0.90 m, conductivities 1.4/2.1 W/(m K), contact resistance 0.12 m² K/W and inner resistance fraction 0.35. A third-harmonic sheet source drives different inner and outer traces. At 73 off-node angles, use the growing and decaying radial harmonic solutions to evaluate the temperature and both Cartesian flux components. Integrate the sine mode analytically along each arc. Zero-length arcs use the pointwise limit.

| Error (unit in field name) | Maximum across the three resolutions |
|---|---:|
| `inner_temperature_K` | 2.90046e-15 |
| `inner_vector_flux_W_m2` | 4.85381e-14 |
| `inner_arc_W_m` | 4.88498e-15 |
| `inner_arc_mean_temperature_K` | 1.49880e-15 |
| `outer_temperature_K` | 4.51028e-15 |
| `outer_vector_flux_W_m2` | 5.58463e-14 |
| `outer_arc_W_m` | 8.33717e-15 |
| `outer_arc_mean_temperature_K` | 1.99840e-15 |
| `direct_arc_jump_error_K` | 7.21645e-16 |
| `arc_mean_contact_jump_K` | 6.93889e-16 |
| `arc_generation_balance_W_m` | 7.21645e-15 |
| `inner_bulk_W_m` | 3.99680e-15 |
| `outer_bulk_W_m` | 1.84376e-14 |
| `composite_sector_W_m` | 2.25412e-14 |

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q -o junit_family=legacy \
  tests/test_layered_annulus.py::test_circular_boundary_field_at_off_grid_contact_angles --junitxml=offgrid-contact.xml
```

[Per-case measurements](offgrid-contact.json) · [Chinese tutorial and exercises](https://github.com/cxs503/TensorAcademy/blob/66c3769d91a56bd08e6fbad1697dfca256839d88/public/content/benchmarks-verified-offgrid-contact.json)

## Sourced sector

Use radii 0.31/0.64/0.95 m, conductivity 1.7 W/(m K), source x² and fixed wall temperatures from T = x − x⁴/(12k). Fourier’s law gives q = (−k + x³/3, 0). Integrate this vector along each radial cut and integrate x² over the intervening area. The four signed integrals on the sector perimeter must sum to its generation.

| Error (unit in field name) | Maximum across the three resolutions |
|---|---:|
| `inner_cut_W_m` | 5.55112e-16 |
| `inner_sector_balance_W_m` | 3.69149e-15 |
| `outer_cut_W_m` | 4.44089e-16 |
| `outer_sector_balance_W_m` | 2.71450e-14 |

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q -o junit_family=legacy \
  tests/test_layered_annulus.py::test_sourced_sector_heat_balance --junitxml=sourced-sector.xml
```

[Per-case measurements](sourced-sector.json) · [Chinese tutorial and exercises](https://github.com/cxs503/TensorAcademy/blob/66c3769d91a56bd08e6fbad1697dfca256839d88/public/content/benchmarks-verified-sourced-sector.json)

## Bulk sheet sector

Use radii 0.31/0.62/0.97 m, conductivities 1.4/2.1 W/(m K), wall temperatures 0.3/1.2 K and contact resistance 0.15 m² K/W. Each layer has a separate quadratic bulk source. The sheet source is 0.4 + 0.6 sin θ. Independently integrate each bulk source with SciPy double quadrature including the radial Jacobian. Add the analytic sheet integral b[0.4(v−u) + 0.6(cos u−cos v)] and compare the total with the external perimeter outflow.

| Error (unit in field name) | Maximum across the three resolutions |
|---|---:|
| `layer_0_source_integral_W_m` | 1.11022e-16 |
| `layer_0_outflow_W_m` | 2.35367e-14 |
| `layer_1_source_integral_W_m` | 5.55112e-17 |
| `layer_1_outflow_W_m` | 1.28564e-13 |
| `external_perimeter_balance_W_m` | 1.32561e-13 |

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q -o junit_family=legacy \
  tests/test_layered_annulus.py::test_sector_generation_with_bulk_and_sheet_heating --junitxml=bulk-sheet-sector.xml
```

[Per-case measurements](bulk-sheet-sector.json) · [Chinese tutorial and exercises](https://github.com/cxs503/TensorAcademy/blob/66c3769d91a56bd08e6fbad1697dfca256839d88/public/content/benchmarks-verified-bulk-sheet-sector.json)
