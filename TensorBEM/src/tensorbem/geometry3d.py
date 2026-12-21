"""3D geometry utilities for TensorBEM.

Provides icosphere mesh generation and a simple TriangleMesh class.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple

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
        new_vertices = vertices.copy()
        new_faces = []
        mid_cache = {}
        
        for face in faces:
            v0, v1, v2 = face
            # Compute midpoints
            def get_mid(i, j):
                key = tuple(sorted([i, j]))
                if key not in mid_cache:
                    mid = (vertices[i] + vertices[j]) / 2
                    mid = mid / np.linalg.norm(mid) * radius
                    mid_cache[key] = len(new_vertices)
                    new_vertices = np.vstack([new_vertices, mid])
                return mid_cache[key]
            
            m01 = get_mid(v0, v1)
            m12 = get_mid(v1, v2)
            m20 = get_mid(v2, v0)
            
            # Create 4 new triangles
            new_faces.append([v0, m01, m20])
            new_faces.append([v1, m12, m01])
            new_faces.append([v2, m20, m12])
            new_faces.append([m01, m12, m20])
        
        vertices = new_vertices
        faces = np.array(new_faces)
    
    return TriangleMesh(vertices, faces)
