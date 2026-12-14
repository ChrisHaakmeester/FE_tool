"""Rule-based selection of nodes ("faces" and "points").

A Selection is just a set of node ids. For loads on a face, the surface triangles whose
three nodes are all in the selection are used (see Selection.triangles).
"""
from dataclasses import dataclass
import numpy as np
from fe_tool.mesh import TetMesh as Mesh

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


@dataclass
class Selection:
    node_ids: np.ndarray
    label: str = ""
    # Set when the selection is a known face (see faces.py): the indices, into mesh.boundary_triangles,
    # of exactly the triangles that belong to it.
    tri_ids: np.ndarray = None

    def __post_init__(self):
        self.node_ids = np.unique(np.asarray(self.node_ids, dtype=int))
        if self.tri_ids is not None:
            self.tri_ids = np.asarray(self.tri_ids, dtype=int).reshape(-1)

    def __len__(self):
        return len(self.node_ids)

    def union(self, other: "Selection") -> "Selection":
        """Combine two selections. Exact face triangles are kept only if BOTH sides have them."""
        tri = None
        if self.tri_ids is not None and other.tri_ids is not None:
            tri = np.union1d(self.tri_ids, other.tri_ids)
        return Selection(np.union1d(self.node_ids, other.node_ids), f"{self.label} + {other.label}", tri)

    def triangle_ids(self, mesh: Mesh) -> np.ndarray:
        """Indices (into mesh.boundary_faces) of this selection's surface triangles: those whose
        6 nodes (corners and mid-sides) are all selected."""
        if self.tri_ids is not None:
            return self.tri_ids
        return np.flatnonzero(np.isin(mesh.boundary_tri6, self.node_ids).all(axis=1))

    def triangles(self, mesh: Mesh) -> np.ndarray:
        """Outward 6-node surface triangles of this selection, shape (T, 6)."""
        return mesh.boundary_tri6[self.triangle_ids(mesh)]


def _tol(mesh: Mesh, tol):
    if tol is not None:
        return float(tol)
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    return 1e-6 * span


def _finish(mesh: Mesh, mask: np.ndarray, label: str) -> Selection:
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        raise ValueError(f"{label}: no nodes found. The mesh spans x[{lo[0]:g}, {hi[0]:g}] "
                         f"y[{lo[1]:g}, {hi[1]:g}] z[{lo[2]:g}, {hi[2]:g}]")
    return Selection(ids, label)


def select_plane(mesh: Mesh, normal, offset: float = 0.0, tol=None) -> Selection:
    """Nodes on the plane  normal . x = offset.  normal may be 'x', 'y', 'z' or a 3-vector."""
    n = np.array(_AXES[normal] if isinstance(normal, str) else normal, dtype=float)
    n = n / np.linalg.norm(n)
    dist = mesh.nodes @ n - offset
    label = f"plane {normal}={offset:g}" if isinstance(normal, str) else f"plane n={tuple(float(v) for v in np.round(n, 3))} d={offset:g}"
    return _finish(mesh, np.abs(dist) <= _tol(mesh, tol), label)


def select_box(mesh: Mesh, lo, hi, tol=None) -> Selection:
    """Nodes inside the axis-aligned box lo..hi (inclusive)."""
    t = _tol(mesh, tol)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mask = ((mesh.nodes >= lo - t) & (mesh.nodes <= hi + t)).all(axis=1)
    return _finish(mesh, mask, f"box {tuple(lo)}..{tuple(hi)}")


def select_sphere(mesh: Mesh, center, radius: float) -> Selection:
    """Nodes within `radius` of `center`."""
    d = np.linalg.norm(mesh.nodes - np.asarray(center, float), axis=1)
    return _finish(mesh, d <= radius, f"sphere c={tuple(center)} r={radius:g}")


def select_nearest(mesh: Mesh, point) -> Selection:
    """The single node closest to `point`."""
    d = np.linalg.norm(mesh.nodes - np.asarray(point, float), axis=1)
    i = int(np.argmin(d))
    return Selection([i], f"node {i} (nearest to {tuple(point)})")


def select_nodes(mesh: Mesh, ids, label: str = "") -> Selection:
    """Nodes by explicit id."""
    ids = np.asarray(ids, dtype=int)
    if ids.size == 0 or ids.min() < 0 or ids.max() >= mesh.n_nodes:
        raise ValueError("select_nodes: empty list or node id out of range")
    return Selection(ids, label or f"nodes {ids.tolist()[:6]}")
