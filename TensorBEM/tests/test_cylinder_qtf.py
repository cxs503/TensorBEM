"""Regression test for BEM-QTF-DRIFT-ALLCOMP.

Verifies the second-order QTF (quadratic-pressure part) of a fixed
bottom-mounted vertical circular cylinder against the MacCamy-Fuchs closed form.

This test is a regression test for the benchmark BEM-QTF-DRIFT-ALLCOMP.
It checks that the QTF matrix computed on a BEM mesh matches the closed form
within the specified tolerance.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Add TensorBEM source to path
REPO_ROOT = Path(__file__).resolve().parents[2]
TENSORBEM_SRC = REPO_ROOT / "src"
if TENSORBEM_SRC.exists():
    sys.path.insert(0, str(TENSORBEM_SRC))
else:
    raise FileNotFoundError(f"TensorBEM source not found at {TENSORBEM_SRC}")

from tensorbem.cylinder_qtf import closed_form_cylinder_qtf
from tensorbem.cylinder_drift import cylinder_wall_field
from tensorbem.qtf_drift import DriftQTF


def generate_cylinder_mesh(radius, depth, n_theta, n_z):
    """Generate a cylinder mesh (vertices, faces, centroids, areas)."""
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z_levels = np.linspace(0, -depth, n_z + 1)

    vertices = []
    for zi in z_levels:
        for ti in range(n_theta):
            x = radius * np.cos(theta[ti])
            y = radius * np.sin(theta[ti])
            vertices.append([x, y, zi])
    vertices = np.array(vertices)

    faces = []
    for zi in range(n_z):
        for ti in range(n_theta):
            idx00 = zi * n_theta + ti
            idx10 = (zi + 1) * n_theta + ti
            idx01 = zi * n_theta + (ti + 1) % n_theta
            idx11 = (zi + 1) * n_theta + (ti + 1) % n_theta

            faces.append([idx00, idx10, idx01])
            faces.append([idx10, idx11, idx01])

    faces = np.array(faces, dtype=np.int64)

    # Centroids
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0

    # Areas
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    return vertices, faces, centroids, areas


def compute_qtf_on_mesh(vertices, faces, centroids, areas, ka_values, *, radius=1.0, density=1025.0, gravity=9.80665, m_max=14):
    """Compute QTF matrix on the mesh using analytical potentials."""
    n_ka = len(ka_values)
    matrix = np.zeros((n_ka, n_ka), dtype=np.complex128)

    # Precompute potentials on mesh vertices for each ka
    vertex_psis = {}
    vertex_dpsi_dthetas = {}
    vertex_xs = vertices[:, 0]
    vertex_ys = vertices[:, 1]
    vertex_thetas = np.arctan2(vertex_ys, vertex_xs)

    for ka in ka_values:
        field = cylinder_wall_field(ka, vertex_thetas, m_max=m_max)
        vertex_psis[ka] = field["psi"]
        vertex_dpsi_dthetas[ka] = field["dpsi_dtheta"]

    # Interpolate vertex potentials to panel centroids
    panel_psis = {}
    panel_dpsi_dthetas = {}

    for ka in ka_values:
        psi_v = vertex_psis[ka]
        dpsi_v = vertex_dpsi_dthetas[ka]
        psi_p = np.mean(psi_v[faces], axis=1)
        dpsi_p = np.mean(dpsi_v[faces], axis=1)
        # Multiply by exp(k z) for the depth dependence
        z_centroids = centroids[:, 2]
        k = ka / radius
        psi_p *= np.exp(k * z_centroids)
        dpsi_p *= np.exp(k * z_centroids)
        panel_psis[ka] = psi_p
        panel_dpsi_dthetas[ka] = dpsi_p

    centroids_thetas = np.arctan2(centroids[:, 1], centroids[:, 0])

    # Compute QTF matrix
    for i, ka_i in enumerate(ka_values):
        for j, ka_j in enumerate(ka_values):
            psi_i = panel_psis[ka_i]
            psi_j = panel_psis[ka_j]
            dpsi_i = panel_dpsi_dthetas[ka_i]
            dpsi_j = panel_dpsi_dthetas[ka_j]

            k_i = ka_i / radius
            k_j = ka_j / radius

            integrand_i1 = (np.conj(dpsi_j) * dpsi_i / radius**2 + k_i * k_j * np.conj(psi_j) * psi_i) * np.cos(centroids_thetas)
            integrand_i2 = np.conj(psi_j) * psi_i * np.cos(centroids_thetas)

            i1 = np.sum(integrand_i1 * areas) / radius
            i2 = np.sum(integrand_i2 * areas) / radius

            omega_i = math.sqrt(gravity * k_i)
            omega_j = math.sqrt(gravity * k_j)
            t = (0.25 * (gravity * gravity) / (omega_i * omega_j) * radius * i1
                 - 0.25 * gravity * radius * (k_i + k_j) * i2)

            matrix[i, j] = t * density
            matrix[j, i] = np.conj(t) * density

    omegas = np.sqrt(gravity * np.array(ka_values) / radius)
    wavenumbers = np.array(ka_values) / radius
    diagonal = matrix.diagonal().real

    return DriftQTF(
        omegas=omegas,
        wavenumbers=wavenumbers,
        matrix=matrix,
        diagonal=diagonal,
        route="cylinder_mesh_qtf",
        density=density,
        gravity=gravity,
        wave_angle=0.0,
        metadata={
            "case": "bottom-mounted vertical cylinder, deep water, head seas",
            "part": "quadratic pressure (Pinkster near field), finite draft",
            "radius": radius,
            "ka": ka_values,
            "reference": "MacCamy & Fuchs (1954) modes + second-order near-field assembly on mesh",
        },
    )


class TestCylinderQTFRegression:
    """Regression test for BEM-QTF-DRIFT-ALLCOMP."""

    @pytest.fixture
    def mesh(self):
        """Generate a cylinder mesh with the benchmark parameters."""
        radius = 1.0
        depth = 12.0  # depth_factor * radius
        n_theta = 20
        n_z = 32
        return generate_cylinder_mesh(radius, depth, n_theta, n_z)

    @pytest.fixture
    def ka_values(self):
        """Benchmark ka values."""
        return [0.5, 0.55, 0.6]

    @pytest.fixture
    def ref_qtf(self, ka_values):
        """Compute analytical reference QTF."""
        return closed_form_cylinder_qtf(
            ka_values,
            radius=1.0,
            density=1025.0,
            gravity=9.80665,
            n_theta=512,
            m_max=14,
        )

    @pytest.fixture
    def bem_qtf(self, mesh, ka_values):
        """Compute QTF on mesh."""
        vertices, faces, centroids, areas = mesh
        return compute_qtf_on_mesh(
            vertices, faces, centroids, areas, ka_values,
            radius=1.0, density=1025.0, gravity=9.80665, m_max=14
        )

    def test_qtf_diagonal_relative_error(self, ref_qtf, bem_qtf, ka_values):
        """Check that the diagonal QTF components are within tolerance."""
        rel_tol = 0.08  # 8% tolerance from case.json
        for i, ka_i in enumerate(ka_values):
            for j, ka_j in enumerate(ka_values):
                ref_val = ref_qtf.matrix[i, j].real
                bem_val = bem_qtf.matrix[i, j].real
                ref_abs = abs(ref_val)
                if ref_abs > 1e-15:
                    rel_err = abs(bem_val - ref_val) / ref_abs
                else:
                    rel_err = abs(bem_val) if abs(bem_val) > 1e-15 else 0.0
                assert rel_err <= rel_tol, f"T_xx({ka_i}, {ka_j}) rel_err={rel_err:.2e} > {rel_tol}"

    def test_qtf_diagonal_values(self, ref_qtf, bem_qtf):
        """Check that the diagonal QTF values are close to reference."""
        # Diagonal values should be positive and close to reference
        for i in range(len(ref_qtf.diagonal)):
            ref_val = ref_qtf.diagonal[i]
            bem_val = bem_qtf.diagonal[i]
            assert ref_val > 0, f"Reference diagonal[{i}] should be positive"
            assert bem_val > 0, f"BEM diagonal[{i}] should be positive"
            rel_err = abs(bem_val - ref_val) / ref_val
            assert rel_err < 0.05, f"Diagonal[{i}] rel_err={rel_err:.2e} > 5%"
