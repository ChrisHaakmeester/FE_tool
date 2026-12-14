"""The mesh every part of the tool shares: quadratic tetrahedra (Tet10).

    mesh = read_inp("part.inp")           # from fe_tool.mesher.inp
    mesh.nodes          (N, 3)  float     coordinates, in mesh.units
    mesh.elements       (M, 10) int       node indices, 0-based, Abaqus C3D10 order
    mesh.surfaces       {name: (K, 2)}    (element index, local face 0..3) of each boundary face
    mesh.node_sets      {name: (n,)}      node indices

C3D10 node order: corners 0, 1, 2, 3, then the mid-side nodes of the edges
(0,1) (1,2) (2,0) (0,3) (1,3) (2,3), as nodes 4..9.
Local faces 0..3 are Abaqus faces S1..S4.

Everything here is 0-based. The .inp file is 1-based; only fe_tool.mesher.inp
deals with that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

# Corner nodes of each local face (Abaqus S1..S4). For a positive-volume
# element the right-hand normal of this order points INTO the element.
FACE_CORNERS = np.array([(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)])

# Mid-side node of each edge, keyed by its two corner nodes.
EDGE_MIDSIDE = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}


def _midside(a: int, b: int) -> int:
    return EDGE_MIDSIDE[(min(a, b), max(a, b))]


def _outward_tri6(face: int) -> list[int]:
    """Local node numbers of one face as a 6-node triangle whose normal points OUT:
    3 corners (reversed from the Abaqus order), then the mid-sides of edges c0-c1, c1-c2, c2-c0."""
    a, b, c = FACE_CORNERS[face]
    c0, c1, c2 = a, c, b                       # reversed, so the normal points out
    return [c0, c1, c2, _midside(c0, c1), _midside(c1, c2), _midside(c2, c0)]


# (4, 6) local node numbers of each face as an outward 6-node triangle
FACE_TRI6 = np.array([_outward_tri6(f) for f in range(4)])


@dataclass
class TetMesh:
    nodes: np.ndarray
    elements: np.ndarray
    surfaces: dict = field(default_factory=dict)
    node_sets: dict = field(default_factory=dict)
    units: str = ""                            # length unit, e.g. "mm" (from the .inp header)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.elements = np.asarray(self.elements, dtype=np.int64)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError(f"nodes must have shape (N, 3), got {self.nodes.shape}")
        if self.elements.ndim != 2 or self.elements.shape[1] != 10:
            raise ValueError(f"elements must be 10-node tetrahedra, shape (M, 10), got {self.elements.shape}")
        if self.elements.size and (self.elements.min() < 0 or self.elements.max() >= len(self.nodes)):
            raise ValueError("elements refer to a node that does not exist")
        self.surfaces = {k: np.asarray(v, dtype=np.int64).reshape(-1, 2) for k, v in self.surfaces.items()}
        self.node_sets = {k: np.unique(np.asarray(v, dtype=np.int64)) for k, v in self.node_sets.items()}

    @classmethod
    def from_tet4(cls, nodes, elements, **kwargs) -> "TetMesh":
        """Make a straight-sided Tet10 mesh from 4-node tetrahedra by adding a node at the
        middle of every edge (shared by the elements that share the edge). For test meshes."""
        nodes = np.asarray(nodes, dtype=float)
        elements = np.asarray(elements, dtype=np.int64)
        local_edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]        # -> C3D10 nodes 4..9
        pairs = np.sort(np.stack([elements[:, [a, b]] for a, b in local_edges], axis=1), axis=2)  # (M, 6, 2)
        unique, inverse = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        mid = 0.5 * (nodes[unique[:, 0]] + nodes[unique[:, 1]])
        mid_ids = len(nodes) + inverse.reshape(-1, 6)
        return cls(np.vstack([nodes, mid]), np.hstack([elements, mid_ids]), **kwargs)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_dofs(self) -> int:
        return 3 * self.n_nodes

    def volumes(self) -> np.ndarray:
        """(M,) volume of each element (from its corners; exact for straight-sided Tet10)."""
        c = self.nodes[self.elements[:, :4]]
        return np.einsum("ij,ij->i", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0]) / 6.0

    @cached_property
    def boundary_faces(self) -> np.ndarray:
        """(K, 2) (element index, local face) of every face on the outside of the part."""
        corners = self.elements[:, FACE_CORNERS]                      # (M, 4, 3)
        key = np.sort(corners.reshape(-1, 3), axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        if counts.max() > 2:
            raise ValueError("Mesh is not valid: a face is shared by more than 2 elements")
        on_surface = np.flatnonzero(counts[inverse.reshape(-1)] == 1)   # ascending element*4 + face
        return np.column_stack([on_surface // 4, on_surface % 4])

    @cached_property
    def boundary_tri6(self) -> np.ndarray:
        """(K, 6) outward 6-node triangles of every boundary face, in the order of boundary_faces.
        Columns: 3 corners, then the mid-sides of edges c0-c1, c1-c2, c2-c0."""
        return self.face_tri6(self.boundary_faces)

    @property
    def boundary_triangles(self) -> np.ndarray:
        """(K, 3) corner nodes of every boundary face, outward. For drawing and clicking:
        the elements have straight edges, so these flat triangles ARE the surface."""
        return self.boundary_tri6[:, :3]

    def boundary_ids(self, faces) -> np.ndarray:
        """Positions in boundary_faces of the given (element, local face) pairs."""
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 2)
        code = self.boundary_faces[:, 0] * 4 + self.boundary_faces[:, 1]   # sorted, see boundary_faces
        wanted = faces[:, 0] * 4 + faces[:, 1]
        pos = np.searchsorted(code, wanted)
        if np.any(pos >= len(code)) or np.any(code[np.minimum(pos, len(code) - 1)] != wanted):
            raise ValueError("some of these faces are not on the outside of the part")
        return pos

    def face_tri6(self, faces) -> np.ndarray:
        """(K, 6) global node indices of the given (element, local face) pairs, as outward 6-node triangles."""
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 2)
        return self.elements[faces[:, :1], FACE_TRI6[faces[:, 1]]]

    def surface_tri6(self, name: str) -> np.ndarray:
        """(K, 6) outward 6-node triangles of a named surface, e.g. 'SURF_3'."""
        if name not in self.surfaces:
            raise KeyError(f"no surface called '{name}'. Surfaces: {', '.join(self.surfaces)}")
        return self.face_tri6(self.surfaces[name])

    def surface_info(self, name: str) -> dict:
        """Area, area-weighted centroid and average outward unit normal of a named surface."""
        tri = self.surface_tri6(name)[:, :3]
        a, b, c = (self.nodes[tri[:, i]] for i in range(3))
        n = 0.5 * np.cross(b - a, c - a)                              # area-weighted normals
        area = np.linalg.norm(n, axis=1)
        total = area.sum()
        normal = n.sum(axis=0)
        return {"area": total,
                "centroid": ((a + b + c) / 3 * area[:, None]).sum(axis=0) / total,
                "normal": normal / (np.linalg.norm(normal) or 1.0)}
