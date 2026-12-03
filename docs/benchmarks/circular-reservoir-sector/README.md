# Heat exchange between a circular conducting sheet and a reservoir

Two concentric annuli occupy radii 0.4 to 0.7 m and 0.7 to 1 m. Their thermal conductivities are 1.3 and 2.1 W/(m K). The joint has a contact resistance of 0.3 m² K/W, with 40% on its inner side. A sheet of tangential conductivity 0.22 W/K exchanges heat with a 0.6 K reservoir at 0.8 W/(m² K). Heat rates below are per unit axial length.

The circular formulation samples each ring at 15, 32 or 64 equally spaced panels. Each resolution uses both fixed wall temperatures, inner prescribed flux with an outer film, or outer prescribed flux with an inner film. The film coefficient on the opposite wall is 2.7 W/(m² K). Each wall combination is tested at panel boundaries and off-grid angles. The latter include reversed arcs and an arc crossing the angular origin.

## Independent reference

Write the prescribed sheet temperature as T(θ) = 1 + cos(3θ + 0.2) K. Fourier’s law gives the cut current as 0.22 × 3 / 0.7 × sin(3θ + 0.2) W/m. Between signed angles u and v, integration of the local film loss gives 0.7 × 0.8 × [0.4(v − u) + (sin(3v + 0.2) − sin(3u + 0.2))/3] W/m. The harmonic radial fields in each annulus supply independent temperature and flux references. The regression checks radial inflow and outflow, tangential outflow, reservoir exchange and generation individually before assembling the balance.

## Reproduce and compare

From the repository root with Python, NumPy, SciPy and pytest installed, run

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q -o junit_family=legacy \
  tests/test_layered_annulus.py::test_sheet_sector_with_conduction_and_reservoir \
  --junitxml=contact.xml
```

The XML records 19 absolute errors for each of 18 parameter combinations. Each assertion uses a threshold of 1e−11 in the quantity’s own units. All 342 values from solver commit `5c3a457ecf624620986a793e2b413b19f3420190` reproduced the archived tutorial values exactly in the verification environment. Floating-point roundoff may vary across libraries. [Per-case measurements](measurements.json) · [Chinese lesson and exercises](https://github.com/cxs503/TensorAcademy/blob/66c3769d91a56bd08e6fbad1697dfca256839d88/public/content/benchmarks-verified-reservoir-sector.json)

| Quantity | Maximum absolute error (W/m) |
| --- | ---: |
| Reservoir exchange | 3.3862e−14 |
| Cut current | 6.1062e−15 |
| Sheet generation | 2.6645e−15 |
| Independently assembled balance | 2.7645e−14 |

These measurements cover concentric interfaces, constant material properties and one third-order circumferential harmonic. They verify the manufactured solution at all three resolutions. Polygonal geometry convergence and comparison with physical measurements require separate cases.
