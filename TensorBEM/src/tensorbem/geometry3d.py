"""3D geometry utilities for TensorBEM.

Provides icosphere mesh generation and a simple TriangleMesh class.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, NamedTuple
from numpy.typing import NDArray

FloatArray = np.ndarray


@dataclass
class TriangleMesh:
    """A simple triangle mesh."""
    vertices: FloatArray
    faces: np.ndarray

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def panel_count(self) -> int:
        return len(self.faces)

    @property
    def centroids(self) -> FloatArray:
        return self.vertices[self.faces].mean(axis=1)

    @property
    def areas(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        return 0.5 * np.linalg.norm(cross, axis=1)

    @property
    def normals(self) -> FloatArray:
        """Unit outward normals for each triangle."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        lengths = np.linalg.norm(cross, axis=1, keepdims=True)
        lengths = np.where(lengths > 0, lengths, 1.0)
        return cross / lengths

    @property
    def v0(self) -> FloatArray:
        return self.vertices[self.faces[:, 0]]

    @property
    def v1(self) -> FloatArray:
        return self.vertices[self.faces[:, 1]]

    @property
    def v2(self) -> FloatArray:
        return self.vertices[self.faces[:, 2]]

    @property
    def surface_area(self) -> float:
        return float(np.sum(self.areas))


def icosphere(subdivisions: int, radius: float = 1.0) -> TriangleMesh:
    """Create an icosphere mesh.
    
    Parameters
    ----------
    subdivisions : int
        Number of subdivisions.
    radius : float
        Radius of the sphere.
        
    Returns
    -------
    TriangleMesh
    """
    # Golden ratio
    phi = (1 + np.sqrt(5)) / 2
    
    # Icosahedron vertices
    vertices = np.array([
        [-1, phi, 0],
        [1, phi, 0],
        [-1, -phi, 0],
        [1, -phi, 0],
        [0, -1, phi],
        [0, 1, phi],
        [0, -1, -phi],
        [0, 1, -phi],
        [phi, 0, -1],
        [phi, 0, 1],
        [-phi, 0, -1],
        [-phi, 0, 1],
    ])
    
    # Normalize to radius
    vertices = vertices / np.linalg.norm(vertices, axis=1, keepdims=True) * radius
    
    # Icosahedron faces (12 triangles)
    faces = np.array([
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ])
    
    # Subdivide
    for _ in range(subdivisions):
        new_vertices_list = [vertices]
        new_faces = []
        mid_cache = {}
        
        for face in faces:
            v0, v1, v2 = face
            # Compute midpoints
            def get_mid(i, j, _nv=new_vertices_list):
                key = tuple(sorted([i, j]))
                if key not in mid_cache:
                    mid = (vertices[i] + vertices[j]) / 2.0
                    norm = np.linalg.norm(mid)
                    if norm > 1e-15:
                        mid = mid / norm * radius
                    else:
                        # Degenerate edge, use average of all vertices
                        mid = vertices.mean(axis=0)
                        mid = mid / np.linalg.norm(mid) * radius
                    mid_cache[key] = len(_nv)
                    _nv.append(mid)
                return mid_cache[key]
            
            m01 = get_mid(v0, v1)
            m12 = get_mid(v1, v2)
            m20 = get_mid(v2, v0)
            
            # Create 4 new triangles
            new_faces.append([v0, m01, m20])
            new_faces.append([v1, m12, m01])
            new_faces.append([v2, m20, m12])
            new_faces.append([m01, m12, m20])
        
        vertices = np.vstack(new_vertices_list)
        faces = np.array(new_faces)
    
    # Filter out degenerate triangles (zero area).
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > 1e-12
    valid_faces = faces[valid]
    if len(valid_faces) == 0:
        raise ValueError("icosphere produced no valid triangles")
    return TriangleMesh(vertices, valid_faces)


# ---------------------------------------------------------------------------
# SurfaceMesh3D - 3D surface mesh for BEM
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceMesh3D:
    """A 3D surface mesh for BEM discretisation.

    Vertices have shape (N, 3); faces have shape (M, 3) with vertex indices.
    """

    vertices: FloatArray
    faces: NDArray[np.int64]

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=float)
        faces = np.asarray(self.faces, dtype=np.int64)
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", faces)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (M, 3)")
        if not np.isfinite(verts).all():
            raise ValueError("vertices must all be finite")
        if not np.isfinite(faces).all():
            raise ValueError("faces must all be finite")

    @property
    def panel_count(self) -> int:
        return int(len(self.faces))

    @property
    def vertex_count(self) -> int:
        """Number of mesh vertices (the nodal recovery path needs it)."""
        return int(len(self.vertices))

    @property
    def areas(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return 0.5 * np.linalg.norm(cross, axis=1)

    @property
    def centroids(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return (v0 + v1 + v2) / 3.0

    @property
    def normals(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(cross, axis=1)
        lengths = np.where(lengths == 0.0, 1.0, lengths)
        return cross / lengths[:, None]

    @property
    def v0(self) -> FloatArray:
        """First vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 0]]

    @property
    def v1(self) -> FloatArray:
        """Second vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 1]]

    @property
    def v2(self) -> FloatArray:
        """Third vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 2]]

    @property
    def h_max(self) -> float:
        """Maximum panel edge length."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        edges = np.concatenate([
            np.linalg.norm(v1 - v0, axis=1),
            np.linalg.norm(v2 - v1, axis=1),
            np.linalg.norm(v0 - v2, axis=1),
        ])
        return float(np.max(edges))


@dataclass(frozen=True)
class WettedHullMesh:
    """A wetted hull mesh (extends SurfaceMesh3D with hull-specific properties)."""

    vertices: FloatArray
    faces: NDArray[np.int64]

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=float)
        faces = np.asarray(self.faces, dtype=np.int64)
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "faces", faces)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape (M, 3)")

    @property
    def panel_count(self) -> int:
        return int(len(self.faces))

    @property
    def vertex_count(self) -> int:
        """Number of mesh vertices (the nodal recovery path needs it)."""
        return int(len(self.vertices))

    @property
    def v0(self) -> FloatArray:
        """First vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 0]]

    @property
    def v1(self) -> FloatArray:
        """Second vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 1]]

    @property
    def v2(self) -> FloatArray:
        """Third vertex of each triangle (shape (M, 3))."""
        return self.vertices[self.faces[:, 2]]

    @property
    def areas(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return 0.5 * np.linalg.norm(cross, axis=1)

    @property
    def centroids(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return (v0 + v1 + v2) / 3.0

    @property
    def normals(self) -> FloatArray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(cross, axis=1)
        lengths = np.where(lengths == 0.0, 1.0, lengths)
        return cross / lengths[:, None]

    @property
    def h_max(self) -> float:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        edges = np.concatenate([
            np.linalg.norm(v1 - v0, axis=1),
            np.linalg.norm(v2 - v1, axis=1),
            np.linalg.norm(v0 - v2, axis=1),
        ])
        return float(np.max(edges))


def hemisphere_hull_mesh(subdivisions: int = 4, radius: float = 1.0) -> WettedHullMesh:
    """Create a hemisphere hull mesh (flat face at z=0, curved surface below)."""
    # Use icosphere subdivision and clip to hemisphere
    mesh = icosphere(subdivisions, radius)
    # Keep only vertices with z <= 0 (lower hemisphere)
    mask = mesh.vertices[:, 2] <= 1e-10
    new_vertices = mesh.vertices[mask]
    # Remap face indices
    old_to_new = {}
    new_idx = 0
    for i, v in enumerate(mesh.vertices):
        if mask[i]:
            old_to_new[i] = new_idx
            new_idx += 1
    new_faces = np.array([[old_to_new[f[0]], old_to_new[f[1]], old_to_new[f[2]]]
                          for f in mesh.faces if mask[f[0]] and mask[f[1]] and mask[f[2]]],
                         dtype=np.int64)
    return WettedHullMesh(vertices=new_vertices, faces=new_faces)


def cylinder_hull_mesh(radius: float = 1.0, depth: float = 10.0,
                       n_theta: int = 64, n_z: int = 32) -> WettedHullMesh:
    """Create a bottom-mounted cylinder hull mesh.

    Parameters
    ----------
    radius : float
        Cylinder radius (m).
    depth : float
        Cylinder draft (m). The cylinder extends from z=0 to z=-depth.
    n_theta : int
        Number of panels around the circumference.
    n_z : int
        Number of panels along the draft direction.
    """
    # Generate vertices
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z_levels = np.linspace(0, -depth, n_z + 1)

    vertices = []
    for zi in z_levels:
        for ti in range(n_theta):
            x = radius * np.cos(theta[ti])
            y = radius * np.sin(theta[ti])
            vertices.append([x, y, zi])
    vertices = np.array(vertices)

    # Generate faces (quadrilateral panels split into two triangles)
    faces = []
    for zi in range(n_z):
        for ti in range(n_theta):
            # Current and next ring indices
            idx00 = zi * n_theta + ti
            idx10 = (zi + 1) * n_theta + ti
            idx01 = zi * n_theta + (ti + 1) % n_theta
            idx11 = (zi + 1) * n_theta + (ti + 1) % n_theta

            # Two triangles per quadrilateral
            faces.append([idx00, idx10, idx01])
            faces.append([idx10, idx11, idx01])

    faces = np.array(faces, dtype=np.int64)
    return WettedHullMesh(vertices=vertices, faces=faces)
