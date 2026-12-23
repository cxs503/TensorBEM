"""Series 60 hull geometry with parameterized bow for shape optimization.

Uses the Wigley parabolic hull form (y = B/2 * (1-(2x/L)^2) * (1-(z/T)^2))
which has Cb = 4/9 ≈ 0.444. For the Series 60 demonstration (Cb=0.6),
we scale the beam to achieve the target block coefficient.

References
----------
- Wigley, W.C.S. (1934). "Some experiments with model forms." Trans. INA.
- Michell, J.H. (1898). Phil. Mag., 45, 106-120.
- ITTC (1978). Report of Performance Committee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .wigley import wigley_hull_mesh

FloatArray = NDArray[np.float64]


@dataclass
class Series60Hull:
    """Series 60 hull geometry with parameterized bow.
    
    Attributes
    ----------
    L, B, T : float
        Length, beam, draft [m].
    Cb : float
        Block coefficient.
    vertices : ndarray (N, 3)
        Hull surface vertices.
    faces : ndarray (M, 3)
        Triangle face indices.
    control_points : ndarray (5, 3)
        Bow control points for shape optimization (x, y, z).
    volume : float
        Displacement volume [m^3].
    """
    L: float
    B: float
    T: float
    Cb: float
    vertices: FloatArray
    faces: NDArray[np.int64]
    control_points: FloatArray
    volume: float
    
    @property
    def panel_count(self) -> int:
        return len(self.faces)
    
    @property
    def wetted_surface_area(self) -> float:
        """Approximate wetted surface area."""
        # ITTC 1957 approximation
        Cm = self.Cb / (self.Cb + 0.025)
        return self.L * (2.0 * self.T + self.B) * (0.453 + 0.442 * self.Cb - 0.295 * math.sqrt(Cm))


def wigley_half_breadth(x_norm: float, z_norm: float, B: float = 1.0) -> float:
    """Wigley parabolic half-breadth y = (B/2)(1-(2x/L)^2)(1-(z/T)^2).
    
    Parameters
    ----------
    x_norm : float
        Normalized longitudinal coordinate x/(L/2), range [-1, 1].
    z_norm : float
        Normalized vertical coordinate z/T, range [-1, 0].
    B : float
        Beam (used for scaling).
    
    Returns
    -------
    float
        Half-breadth y.
    """
    xn = abs(x_norm)
    if xn > 1.0:
        return 0.0
    
    y = 0.5 * B * (1.0 - xn**2) * (1.0 - z_norm**2)
    return max(0.0, y)


def series60_section_area(x_norm: float, B: float, T: float, Cb: float = 0.6) -> float:
    """Section area S(x) for Series 60 hull.
    
    For the Wigley form: S(x) = (2BT/3) * (1 - x_n^2)
    """
    xn = abs(x_norm)
    if xn > 1.0:
        return 0.0
    
    return (2.0 / 3.0) * B * T * max(0.0, 1.0 - xn**2)


def series60_hull_volume(L: float, B: float, T: float, Cb: float = 0.6) -> float:
    """Analytical volume from block coefficient."""
    return Cb * L * B * T


def generate_series60_mesh(
    L: float = 6.0,
    B: float = 0.87,
    T: float = 0.373,
    Cb: float = 0.6,
    nx: int = 40,
    nz: int = 12,
) -> Series60Hull:
    """Generate panel mesh for Series 60 hull.
    
    Uses the Wigley parabolic hull form scaled to match the target Cb.
    The beam is adjusted so that the resulting volume equals Cb * L * B * T.
    
    Parameters
    ----------
    L, B, T : float
        Hull dimensions [m].
    Cb : float
        Block coefficient.
    nx, nz : int
        Number of panels in longitudinal and vertical directions.
    
    Returns
    -------
    Series60Hull
        Hull geometry with mesh.
    """
    # For Wigley form: V = 4LBT/9
    # Target: V = Cb * L * B * T
    # So we need: 4L*B_scaled*T/9 = Cb*L*B*T
    # => B_scaled = (9/4) * Cb * B
    
    B_scaled = (9.0 / 4.0) * Cb * B
    
    # Use the existing Wigley hull mesh generator
    wigley_mesh = wigley_hull_mesh(L, B_scaled, T, nx, nz)
    
    # Generate control points for bow region (5 points)
    # Control points are at x = -L/2 to -L/4, at mid-depth (z=0)
    bow_x = np.linspace(-L/2, -L/4, 5)
    control_points = np.zeros((5, 3))
    for i, x in enumerate(bow_x):
        xn = x / (L/2)
        y = wigley_half_breadth(xn, 0.0, B_scaled)
        control_points[i] = np.array([x, y, 0.0])
    
    return Series60Hull(
        L=L, B=B, T=T, Cb=Cb,
        vertices=wigley_mesh.vertices,
        faces=wigley_mesh.faces,
        control_points=control_points,
        volume=wigley_mesh.volume,
    )


def perturb_bow_control_points(
    hull: Series60Hull,
    control_point_indices: list[int],
    perturbations: FloatArray,
) -> Series60Hull:
    """Perturb bow control points and regenerate mesh.
    
    For the Wigley form, we perturb the beam parameter B directly,
    which affects the half-breadth at all x locations.
    The hull is then scaled to maintain volume conservation.
    
    Parameters
    ----------
    hull : Series60Hull
        Original hull geometry.
    control_point_indices : list[int]
        Indices of control points to perturb (0-4).
    perturbations : ndarray (len(indices), 3)
        Perturbation vectors (dx, dy, dz).
    
    Returns
    -------
    Series60Hull
        New hull geometry with perturbed bow.
    """
    new_control_points = hull.control_points.copy()
    for idx, pert in zip(control_point_indices, perturbations):
        new_control_points[idx] += pert
    
    # For the Wigley form, perturb the beam parameter
    # B_scaled = (9/4) * Cb * B
    # Perturbation in y-direction affects B
    total_perturbation = 0.0
    for idx, pert in zip(control_point_indices, perturbations):
        total_perturbation += float(pert[1])
    
    # Regenerate hull with modified beam
    B_new = hull.B + total_perturbation
    B_scaled_new = (9.0 / 4.0) * hull.Cb * B_new
    
    # Regenerate vertices
    L, T = hull.L, hull.T
    nx, nz = 40, 12
    x_st = np.linspace(-L/2, L/2, nx + 1)
    z_lv = np.linspace(-T, 0.0, nz + 1)
    
    vertices_list = []
    faces_list = []
    
    for i in range(nx):
        for j in range(nz):
            x0, x1 = x_st[i], x_st[i + 1]
            z0, z1 = z_lv[j], z_lv[j + 1]
            
            # Half-breadths at corners (Wigley form with new beam)
            y00 = 0.5 * B_scaled_new * (1.0 - (2.0 * x0 / L)**2) * (1.0 - (z0 / T)**2)
            y10 = 0.5 * B_scaled_new * (1.0 - (2.0 * x1 / L)**2) * (1.0 - (z1 / T)**2)
            y01 = 0.5 * B_scaled_new * (1.0 - (2.0 * x0 / L)**2) * (1.0 - (z1 / T)**2)
            y11 = 0.5 * B_scaled_new * (1.0 - (2.0 * x1 / L)**2) * (1.0 - (z1 / T)**2)
            
            # Starboard side vertices
            p00 = np.array([x0, y00, z0])
            p10 = np.array([x1, y10, z0])
            p01 = np.array([x0, y01, z1])
            p11 = np.array([x1, y11, z1])
            
            # Two triangles per panel
            n_start = len(vertices_list)
            vertices_list.extend([p00, p10, p01, p11])
            faces_list.extend([[n_start, n_start+1, n_start+2],
                             [n_start+1, n_start+3, n_start+2]])
    
    # Mirror to port side
    n_sb = len(vertices_list)
    for i in range(n_sb):
        c = vertices_list[i].copy()
        c[1] = -c[1]
        vertices_list.append(c)
    
    # Add bottom panels
    bottom_vertices = []
    for i in range(nx + 1):
        x = x_st[i]
        y_sb = 0.5 * B_scaled_new * (1.0 - (2.0 * x / L)**2) * (1.0 - (-1.0)**2)
        y_pb = -y_sb
        bottom_vertices.append([x, y_sb, -T])
        bottom_vertices.append([x, y_pb, -T])
    
    n_bottom_start = len(vertices_list)
    vertices_list.extend(bottom_vertices)
    
    for i in range(nx):
        n0 = n_bottom_start + 2*i
        n1 = n_bottom_start + 2*i + 1
        n2 = n_bottom_start + 2*i + 2
        n3 = n_bottom_start + 2*i + 3
        faces_list.extend([[n0, n1, n2], [n1, n3, n2]])
    
    new_vertices = np.array(vertices_list)
    new_faces = np.array(faces_list, dtype=np.int64)
    
    # Recalculate volume
    new_volume = 0.0
    for face in new_faces:
        v0, v1, v2 = new_vertices[face]
        new_volume += np.dot(v0, np.cross(v1, v2)) / 6.0
    new_volume = abs(new_volume)
    
    # Scale vertices to maintain volume conservation
    target_volume = hull.volume
    if new_volume > 1e-10:
        scale_factor = (target_volume / new_volume) ** (1.0/3.0)
        new_vertices[:, 1] *= scale_factor  # Scale y (beam direction)
        # Recalculate volume after scaling
        new_volume = 0.0
        for face in new_faces:
            v0, v1, v2 = new_vertices[face]
            new_volume += np.dot(v0, np.cross(v1, v2)) / 6.0
        new_volume = abs(new_volume)
    
    # Update control points to reflect the scaling
    for i in range(len(new_control_points)):
        new_control_points[i, 1] *= scale_factor
    
    return Series60Hull(
        L=hull.L, B=hull.B, T=hull.T, Cb=hull.Cb,
        vertices=new_vertices,
        faces=new_faces,
        control_points=new_control_points,
        volume=new_volume,
    )


def compute_hull_volume(vertices: FloatArray, faces: NDArray[np.int64]) -> float:
    """Compute hull volume using divergence theorem.
    
    V = integral_V dV = (1/6) * sum_over_faces dot(v0, cross(v1, v2))
    """
    volume = 0.0
    for face in faces:
        v0, v1, v2 = vertices[face]
        volume += np.dot(v0, np.cross(v1, v2)) / 6.0
    return abs(volume)
