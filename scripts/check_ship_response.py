"""Run from the repository root with PYTHONPATH=src and OPENBLAS_NUM_THREADS=1."""
import json
import math
import platform
import resource
from time import perf_counter

import numpy as np
import scipy

from tensorbem.ship_response import Sea, ShipResponse, wigley


def run():
    path = "benchmarks/verified/casepool_bem_cummins_wigley/sweep_medium.npz"
    with np.load(path, allow_pickle=False) as data:
        index = int(np.argmin(abs(data["omega"] - 5.2)))
        w = float(data["omega"][index])
        reference = [float(data[k][index, 2, 2]) for k in ("added_mass", "damping")]
    study = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
             "omega_rad_s": w, "reference_A33_B33": reference, "cases": []}
    for nx, nz in [(12, 4), (20, 6)]:
        s = ShipResponse(Sea(period_s=2*math.pi/w), wigley(nx, nz))
        d = s.diagnostics.copy()
        values = [d["A33_kg"], d["B33_Ns_m"]]
        d["panels"] = len(s.faces)
        d["setup_s"] = s.setup_s
        d["relative_difference"] = (np.array(values)/reference - 1).tolist()
        study["cases"].append(d)
    np.testing.assert_allclose(values, reference, rtol=1e-8)
    if d["balance_N"] > 1e-9 or d["power_balance_W"] > 1e-9:
        raise ArithmeticError("Inconsistent force or power")
    start = perf_counter()
    s.resume()
    max_z = 0.
    for _ in range(10001):
        state = s.sample()
        max_z = max(max_z, abs(state["translationM"][2]))
        s.advance()
    elapsed = perf_counter() - start
    if not 0 < max_z <= abs(s.heave) * (1 + 1e-12):
        raise ArithmeticError("Outside harmonic envelope")
    study.update(states=10001, duration_s=state["timeS"], max_abs_z_m=max_z,
                 evaluation_s=elapsed, sample_hz=10001/elapsed,
                 linux_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return study


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
