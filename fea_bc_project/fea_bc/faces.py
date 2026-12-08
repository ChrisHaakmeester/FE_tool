"""Automatic numbered faces: group the outside triangles into flat faces (same plane, touching).

    faces = find_faces(mesh)          # list of Face, numbered from 1
    bcs.fix(select_face(faces, 1))    # use a face by its number

Works for parts made of flat faces (boxes, brackets, plates). Curved surfaces split into many tiny
faces here; for those, use the surface patches that come from the meshing step instead.
"""
from dataclasses import dataclass
import numpy as np
from .mesh import Mesh
from .selection import Selection
from .loads import triangle_areas_and_normals


@dataclass
class Face:
    id: int
    triangles: np.ndarray     # (T, 3) outward surface triangles of this face
    tri_ids: np.ndarray       # (T,) their indices in mesh.boundary_triangles
    normal: np.ndarray        # (3,) outward unit normal
    offset: float             # plane is  normal . x = offset
    area: float               # mm^2
    center: np.ndarray        # (3,) area-weighted centre

    @property
    def node_ids(self) -> np.ndarray:
        return np.unique(self.triangles)

    @property
    def selection(self) -> Selection:
        return Selection(self.node_ids, f"face {self.id}", tri_ids=self.tri_ids)

    def describe(self) -> str:
        n = self.normal
        c = self.center
        return (f"face {self.id}: faces ({n[0]:+.0f}, {n[1]:+.0f}, {n[2]:+.0f}), area {self.area:g} mm^2, "
                f"centre ({c[0]:g}, {c[1]:g}, {c[2]:g}), {len(self.node_ids)} nodes")


def _components(tri_ids, tris):
    """Split triangles into groups that touch each other along an edge."""
    parent = {i: i for i in tri_ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    owner = {}
    for i in tri_ids:
        a, b, c = tris[i]
        for u, v in ((a, b), (b, c), (c, a)):
            edge = (min(u, v), max(u, v))
            if edge in owner:
                parent[find(i)] = find(owner[edge])
            else:
                owner[edge] = i
    groups = {}
    for i in tri_ids:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def find_faces(mesh: Mesh) -> list:
    tris = mesh.boundary_triangles
    area, normal = triangle_areas_and_normals(mesh.nodes, tris)
    offset = np.einsum("ij,ij->i", normal, mesh.nodes[tris[:, 0]])
    key_n = np.round(normal, 3) + 0.0                       # +0.0 turns -0.0 into 0.0
    key_o = np.round(offset, 5) + 0.0

    planes = {}
    for i in range(len(tris)):
        planes.setdefault((*key_n[i], key_o[i]), []).append(i)

    found = []
    for tri_ids in planes.values():
        for group in _components(tri_ids, tris):
            g = np.array(group)
            a = area[g]
            n = normal[g].mean(axis=0)
            n /= np.linalg.norm(n)
            centroids = mesh.nodes[tris[g]].mean(axis=1)
            found.append((n, float(offset[g].mean()), float(a.sum()),
                          (centroids * a[:, None]).sum(axis=0) / a.sum(), tris[g], g))

    def order(f):                                           # -x, +x, -y, +y, -z, +z, then by position
        axis = int(np.argmax(np.abs(f[0])))
        return (axis, f[0][axis] > 0, round(abs(f[1]), 5))

    found.sort(key=order)
    return [Face(i + 1, t, g, n, o, a, c) for i, (n, o, a, c, t, g) in enumerate(found)]


def get_face(faces: list, face_id: int) -> Face:
    for f in faces:
        if f.id == face_id:
            return f
    raise ValueError(f"there is no face {face_id}; the faces are numbered 1 to {len(faces)}")


def select_face(faces: list, face_id: int) -> Selection:
    return get_face(faces, face_id).selection
