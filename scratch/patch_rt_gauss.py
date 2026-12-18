"""Apply the far-field Gauss-quadrature fix to finite_depth_diffraction.py."""
from pathlib import Path

p = Path("src/tensorbem/finite_depth_diffraction.py")
src = p.read_text()

old_fn = '''def _propagating_amplitudes(
    mesh: PanelMesh,
    sources: np.ndarray,
    nu: float,
    depth: float,
    *,
    gravity: float,
) -> tuple[complex, complex]:
    """Panel-density wrapper of :func:`_mode_amplitudes`."""
    return _mode_amplitudes(
        mesh.centers[:, 0],
        mesh.centers[:, 1],
        sources * mesh.lengths,
        nu,
        depth,
        gravity=gravity,
    )
'''

new_fn = '''def _propagating_amplitudes(
    mesh: PanelMesh,
    sources: np.ndarray,
    nu: float,
    depth: float,
    *,
    gravity: float,
    nodes: int = 8,
) -> tuple[complex, complex]:
    """Elevation amplitudes of the ``+x`` and ``-x`` travelling waves for a panel density.

    Same far-field identity as :func:`_mode_amplitudes`, but the smooth kernel
    factor ``phi0(z) exp(+- i k0 x)`` is integrated with ``nodes``-point Gauss
    quadrature on each straight panel; the density is piecewise constant, so
    only the analytic factor needs quadrature.  A midpoint sum of the panel
    densities (the old implementation) is second order and leaves an O(N^-2)
    residual in the R/T energy balance ``|R|^2 + |T|^2 - 1``; the Gauss form
    is exact to rounding for the smooth factor and restores machine precision.
    """
    if isinstance(nodes, (bool, np.bool_)) or int(nodes) < 2:
        raise ValueError("nodes must be an integer >= 2")
    k0 = finite_depth_wavenumber(nu, depth)
    norm = propagating_mode_norm(k0, depth)
    omega = math.sqrt(nu * gravity)
    scale = 1.0j * omega / gravity * math.cosh(k0 * depth) * (-1.0j / (2.0 * k0 * norm))

    t, w = np.polynomial.legendre.leggauss(int(nodes))
    v0 = mesh.vertices
    v1 = np.roll(v0, -1, axis=0)
    mid = 0.5 * (v0 + v1)
    half = 0.5 * (v1 - v0)
    x = mid[:, 0][:, None] + t[None, :] * half[:, 0][:, None]
    z = mid[:, 1][:, None] + t[None, :] * half[:, 1][:, None]
    phi0 = np.cosh(k0 * (z + depth))
    ds = 0.5 * mesh.lengths[:, None] * w[None, :]
    density = sources[:, None] * ds * phi0
    plus = scale * complex(np.sum(density * np.exp(-1.0j * k0 * x)))
    minus = scale * complex(np.sum(density * np.exp(1.0j * k0 * x)))
    return plus, minus
'''

assert old_fn in src, "old _propagating_amplitudes not found"
src = src.replace(old_fn, new_fn)

old_sig = '''    direction: int = 1,
    panel_nodes: int = 8,
    modes: int | None = None,
) -> FiniteDepthDiffractionResult:'''
new_sig = '''    direction: int = 1,
    panel_nodes: int = 8,
    far_field_nodes: int = 8,
    modes: int | None = None,
) -> FiniteDepthDiffractionResult:'''
assert old_sig in src, "old signature not found"
src = src.replace(old_sig, new_sig)

old_check = '''    if panel_nodes < 2:
        raise ValueError("panel_nodes must be at least 2")
'''
new_check = '''    if panel_nodes < 2:
        raise ValueError("panel_nodes must be at least 2")
    if isinstance(far_field_nodes, (bool, np.bool_)) or int(far_field_nodes) < 2:
        raise ValueError("far_field_nodes must be an integer >= 2")
'''
assert old_check in src, "old check not found"
src = src.replace(old_check, new_check)

old_call = "    plus, minus = _propagating_amplitudes(mesh, sources, nu, depth, gravity=g)\n"
new_call = "    plus, minus = _propagating_amplitudes(mesh, sources, nu, depth, gravity=g, nodes=far_field_nodes)\n"
assert old_call in src, "old call site not found"
src = src.replace(old_call, new_call)

# Document the quadrature choice in the solver docstring.
old_doc = """    Reflection and transmission are normalised by the incident elevation
    amplitude, and ``|R|^2 + |T|^2 = 1`` for a body that neither absorbs nor
    transmits energy is the corresponding energy check (the group velocity is
    the same in both directions, so the flux ratio is the elevation ratio).
    """
new_doc = """    Reflection and transmission are normalised by the incident elevation
    amplitude, and ``|R|^2 + |T|^2 = 1`` for a body that neither absorbs nor
    transmits energy is the corresponding energy check (the group velocity is
    the same in both directions, so the flux ratio is the elevation ratio).
    The far-field mode amplitudes are read from the density with per-panel
    Gauss quadrature (``far_field_nodes``); a midpoint panel sum would leave
    an O(N^-2) energy-balance residual.
    """
assert old_doc in src, "old docstring not found"
src = src.replace(old_doc, new_doc)

p.write_text(src)
print("patched OK")
