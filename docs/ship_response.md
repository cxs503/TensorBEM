# Native ship response and the Wigley C5 reference

Use Python 3.12, NumPy and SciPy. From the root, run
`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/check_ship_response.py`.
The [sample output](ship_response.json) measures one Linux CPU run with the
process peak RSS. Sampling includes creation of Python lists. It excludes
transport, archival, drawing and boundary setup.

```python
from tensorbem.ship_response import Sea, ShipResponse
run = ShipResponse(Sea(heading_deg=30, wave_bearing_deg=180))
run.resume()
print(run.describe())
for _ in range(100):
    print(run.sample())  # export each sample before advancing
    run.advance()
run.pause()
run.reset()
```

Construction solves a new case. Each immutable configuration has its own
clock. Zero speed uses direct 3D Kelvin collocation on wetted triangles in
infinite depth with the exp(−iωt) convention, outgoing waves and no viscous
terms. Wigley uses automatic CHIEF rows as in the native medium sweep.
Heave is the sole free mode. For wave amplitude a, the harmonic response is
z = a F3 / [C − ω²(m + A33) − iωB33]. The total dynamic pressure amplitude
is iρω times the sum of incident, scattered and radiated potentials.
The free surface samples iωφ/g evaluated with the same single and double
layers on two exterior strips. There is no interpolation across the hull.
The grid is sparse and intended for pointwise diagnostics. The display
cannot certify short-wave resolution. The power check compares mean input
and radiation dissipation and the force check includes hydrostatic restoring.
The 400 s envelope check concerns analytic sampling. It cannot test long
time integration drift.

Positive speed selects the steady Neumann–Kelvin Wigley solve in calm
water with prescribed straight track, 12 × 4 half-body panels and mirror
symmetry. Each quadrilateral pressure is repeated on its two display
triangles. Loads use original quadrilateral normals and areas. Surface
points translate with the body. This coarse mode is a signed pressure
diagnostic. Resistance accuracy requires separate grid and far-field checks.

## Output contracts

`tensorbem.ship-model/1` defines the surface grid and zero-based triangle
indices. `tensorbem.ship-state/1` uses seconds, m, m/s, m/s², rad/s,
rad/s², Pa, N and N m. Right-handed x forward, y port, z up. Yaw and wave
**propagation** bearings are positive CCW from world +x. Quaternion wxyz
maps body to world. Translation refers to the mean waterplane origin
(midships for Wigley). Elevation is relative to still water, at the yawed
and horizontally translated grid XY. Dynamic pressure is positive in
compression, applied as −p n dS. Body moments are about the input origin.
These six pressure resultants exclude hydrostatic stiffness, guide reactions,
weight and propulsion. Constrained motion entries are exactly zero.
The method label for sampling is bem-reduced. Direct solves occur only
during setup. No six-DOF maneuvering or wave breaking model is implied.

## C5 forensic reproduction

Run the following from **each** clean revision with PYTHONPATH=src and one
BLAS thread. Both use the identical sweep blob 302871c75dcee8e28d45c81a31e1b90acaf7b981.

```python
from tensorbem.benchmarks import case_bem_cummins_wigley as c
s = c.load_sweep('benchmarks/verified/casepool_bem_cummins_wigley/sweep_medium.npz')
print(c.free_decay_gate(s))
```

| Revision | ζ decay | ζ frequency | C5 relative error |
| --- | ---: | ---: | ---: |
| 1d4ebcc2a50b7c6440c7c08a569f55a976bb7dd3 | .1346015530611902 | .12947445178669487 | 3.95993% |
| af2380dd2441154c8286b71a897c124e5169afd5 | .13375777145011508 | .1295108912724514 | 3.27917% |

The only difference in time_domain.py is [the stage trapezoid
correction](https://github.com/cxs503/TensorBEM/commit/15f1912d2bf43541f46c107f2c871f4e1e7c5a4c).
Stage width is stage × dt / 2. The endpoint sum needs **half** this width.
The old formula doubled that partial interval. The original report remains
a historical reference. Both satisfy 5% with five peaks and period .814 s.
Under the corrected kernel the short C13 control at 50 ms shifts ζ by
1.00657%, and 75 ms by 3.40402%. Both probes are retained against 2%.
The original 2 ms and 3 ms baseline settings are unchanged.
