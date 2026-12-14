"""Turning surface loads into nodal forces on 6-node triangle faces (the faces of Tet10 elements).

A constant load per area t on a flat 6-node triangle of area A gives the "consistent" nodal forces
    corner nodes:    0
    mid-side nodes:  t * A / 3 each
because the integral of each quadratic shape function over the triangle is 0 for a corner and
A/3 for a mid-side node. (Splitting t * A evenly over 3 corners is right only for 3-node triangles.)
The mesher makes straight-sided elements, so every face is a flat triangle and this is exact.

Triangles are (T, 6) node arrays: 3 corners, then the mid-sides of edges c0-c1, c1-c2, c2-c0.
"""
import numpy as np


def triangle_areas_and_normals(nodes, tris):
    """Area (T,) and outward unit normal (T, 3) of each surface triangle (uses the 3 corners)."""
    a, b, c = (nodes[tris[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    return 0.5 * twice_area, cross / twice_area[:, None]


def traction_to_nodal(n_nodes, nodes, tris, traction):
    """Force per area `traction` ((3,) or (T,3), N/mm^2 = MPa) -> global nodal force vector (3N,)."""
    tris = np.asarray(tris)
    if tris.shape[1] != 6:
        raise ValueError(f"surface loads need 6-node triangles (Tet10 faces), got {tris.shape[1]} nodes")
    area, _ = triangle_areas_and_normals(nodes, tris)
    traction = np.broadcast_to(np.asarray(traction, float), (len(tris), 3))
    per_midside = traction * (area / 3.0)[:, None]                 # (T, 3); corners get nothing
    f = np.zeros((n_nodes, 3))
    for k in (3, 4, 5):
        np.add.at(f, tris[:, k], per_midside)
    return f.ravel()


def total_force_to_nodal(n_nodes, nodes, tris, force):
    """Total force (3,) spread over the triangles in proportion to their area (a uniform traction)."""
    area, _ = triangle_areas_and_normals(nodes, tris)
    return traction_to_nodal(n_nodes, nodes, tris, np.asarray(force, float) / area.sum())


def pressure_to_nodal(n_nodes, nodes, tris, p):
    """Pressure p (MPa). Positive p pushes INTO the part (force = -p * outward normal * area)."""
    _, normal = triangle_areas_and_normals(nodes, tris)
    return traction_to_nodal(n_nodes, nodes, tris, -p * normal)
