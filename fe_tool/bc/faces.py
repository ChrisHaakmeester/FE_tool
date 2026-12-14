"""Numbered faces of the part, for picking and for scripts.

    faces = find_faces(mesh)          # list of Face
    bcs.fix(select_face(faces, 1))    # use a face by its number

If the mesh has named surfaces from the mesher (SURF_1, SURF_2, ... in the .inp), those ARE the
faces and keep their numbers, so "face 3" here is SURF_3 in the mesh file. The mesher splits the
surface only at creases sharper than its feature angle, so a hole or a round side is ONE face.

A mesh with no named surfaces (e.g. a sample box) falls back to grouping the outside triangles
into flat faces (same plane, touching), numbered -x, +x, -y, +y, -z, +z.
"""
import re
from dataclasses import dataclass

import numpy as np

from fe_tool.mesh import TetMesh as Mesh
from .selection import Selection
from .loads import triangle_areas_and_normals


@dataclass
class Face:
    id: int
    triangles: np.ndarray     # (T, 6) outward 6-node surface triangles of this face
    tri_ids: np.ndarray       # (T,) their indices in mesh.boundary_faces
    normal: np.ndarray        # (3,) area-weighted average outward unit normal (meaningless if curved)
    area: float               # mm^2
    center: np.ndarray        # (3,) area-weighted centre (for a hole: the middle of the hole)
    flat: bool                # True if every triangle faces the same way
    name: str = ""            # surface name in the mesh file, e.g. "SURF_3"
    label: str = ""           # set for a flat area picked inside a face, e.g. "flat area of face 3"

    @property
    def title(self) -> str:
        return self.label or f"face {self.id}"

    @property
    def node_ids(self) -> np.ndarray:
        """Every node of the face: corners AND mid-side nodes."""
        return np.unique(self.triangles)

    @property
    def selection(self) -> Selection:
        return Selection(self.node_ids, self.title, tri_ids=self.tri_ids)

    @property
    def direction(self) -> str:
        """'+x', '-z', 'slanted' or 'curved'."""
        if not self.flat:
            return "curved"
        axis = int(np.argmax(np.abs(self.normal)))
        if abs(self.normal[axis]) > 0.999:
            return ("+" if self.normal[axis] > 0 else "-") + "xyz"[axis]
        return "slanted"

    def describe(self) -> str:
        c = self.center
        return (f"{self.title}: {self.direction}, area {self.area:.6g} mm^2, "
                f"centre ({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g}), {len(self.node_ids)} nodes")


def _make_face(mesh, face_id, tri_ids, name=""):
    tri_ids = np.asarray(tri_ids, dtype=int)
    tris = mesh.boundary_tri6[tri_ids]
    area, normal = triangle_areas_and_normals(mesh.nodes, tris)
    total = float(area.sum())
    mean = (normal * area[:, None]).sum(axis=0) / total
    flat = bool(np.all(normal @ (mean / (np.linalg.norm(mean) or 1.0)) > 0.9999))
    centroids = mesh.nodes[tris[:, :3]].mean(axis=1)
    return Face(face_id, tris, tri_ids, mean / (np.linalg.norm(mean) or 1.0), total,
                (centroids * area[:, None]).sum(axis=0) / total, flat, name)


def _faces_from_surfaces(mesh):
    faces = []
    for name, pairs in mesh.surfaces.items():
        m = re.fullmatch(r"SURF_(\d+)", name)
        if m and len(pairs):
            faces.append(_make_face(mesh, int(m.group(1)), mesh.boundary_ids(pairs), name))
    return sorted(faces, key=lambda f: f.id)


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


def _flat_faces(mesh):
    tris = mesh.boundary_triangles
    _, normal = triangle_areas_and_normals(mesh.nodes, tris)
    offset = np.einsum("ij,ij->i", normal, mesh.nodes[tris[:, 0]])
    key_n = np.round(normal, 3) + 0.0                       # +0.0 turns -0.0 into 0.0
    key_o = np.round(offset, 5) + 0.0
    planes = {}
    for i in range(len(tris)):
        planes.setdefault((*key_n[i], key_o[i]), []).append(i)
    groups = [g for ids in planes.values() for g in _components(ids, tris)]
    found = [_make_face(mesh, 0, g) for g in groups]

    def order(f):                                           # -x, +x, -y, +y, -z, +z, then by position
        axis = int(np.argmax(np.abs(f.normal)))
        return (axis, f.normal[axis] > 0, round(abs(float(f.normal @ f.center)), 5))

    found.sort(key=order)
    for i, f in enumerate(found):
        f.id = i + 1
    return found


def find_faces(mesh: Mesh) -> list:
    """The part's faces: the mesher's named surfaces if there are any, otherwise flat faces."""
    return _faces_from_surfaces(mesh) or _flat_faces(mesh)


def flat_region(mesh: Mesh, tri_id: int, parent: Face = None, angle_deg: float = 1.0) -> Face:
    """The flat area around surface triangle `tri_id`: the connected triangles that lie in the same plane.

    A flat face that blends smoothly into a fillet (e.g. a beam tip with rounded corners) has no crease,
    so the mesher keeps it in one face with the fillet. Picking a flat area selects just the flat part.
    Each triangle is compared with the CLICKED triangle (not its neighbour), so the area cannot creep
    around a gently curving fillet.
    """
    tris = mesh.boundary_triangles
    _, normal = triangle_areas_and_normals(mesh.nodes, tris)
    seed_n = normal[tri_id]
    seed_p = mesh.nodes[tris[tri_id, 0]]
    span = np.linalg.norm(mesh.nodes.max(0) - mesh.nodes.min(0))
    centroids = mesh.nodes[tris].mean(axis=1)
    same_plane = (normal @ seed_n > np.cos(np.radians(angle_deg))) & \
                 (np.abs((centroids - seed_p) @ seed_n) < 1e-4 * span)
    candidates = set(np.flatnonzero(same_plane).tolist())
    edge_tris = {}
    for t in candidates:
        a, b, c = tris[t]
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((min(u, v), max(u, v)), []).append(t)
    region, todo = {tri_id}, [tri_id]
    while todo:                                             # flood fill across shared edges
        a, b, c = tris[todo.pop()]
        for u, v in ((a, b), (b, c), (c, a)):
            for t in edge_tris.get((min(u, v), max(u, v)), ()):
                if t not in region:
                    region.add(t)
                    todo.append(t)
    face_id = parent.id if parent is not None else 0
    label = f"flat area of face {face_id}" if parent is not None else "flat area"
    face = _make_face(mesh, face_id, sorted(region), parent.name if parent is not None else "")
    face.label = label
    return face


def get_face(faces: list, face_id: int) -> Face:
    for f in faces:
        if f.id == face_id:
            return f
    ids = ", ".join(str(f.id) for f in faces)
    raise ValueError(f"there is no face {face_id}; the faces are {ids}")


def select_face(faces: list, face_id: int) -> Selection:
    return get_face(faces, face_id).selection
