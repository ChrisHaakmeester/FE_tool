"""The click-to-apply logic, with no window code in it (so it is testable and a GUI can reuse it).

    session = PickerSession(mesh)
    session.pick_triangle(tri_id, point)     # what a click on the part resolves to
    session.apply_fixed("xyz")               # "this face is fixed"
    session.apply_force((0, 0, -500))        # "this face has a total force of 500 N downward"
    fixed_dofs, fixed_values, f = session.bcs.build()
"""
import numpy as np
from fe_tool.mesh import TetMesh as Mesh
from .model import BoundaryConditions, BCItem
from .faces import find_faces, flat_region, Face
from .selection import Selection

FACE, FLAT, POINT = "face", "flat", "point"   # whole face / just the flat area clicked / one node


def _fmt(v):
    return f"{v:g}"


def ray_triangles(origin, direction, nodes, tris):
    """(triangle index, 3D point) of the nearest triangle (rows of `tris`, node ids into `nodes`)
    hit by the ray origin + t * direction, t > 0; None if it misses them all.
    Moller-Trumbore ray / triangle intersection, all triangles at once."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    a, b, c = (nodes[tris[:, i]] for i in range(3))
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12 * np.abs(det).max()
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-9
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t > 0)
    if not hit.any():
        return None
    i = int(np.flatnonzero(hit)[np.argmin(t[hit])])
    return i, o + t[i] * d


class PickerSession:
    def __init__(self, mesh: Mesh, bcs: BoundaryConditions = None):
        self.mesh = mesh
        self.faces = find_faces(mesh)
        self.bcs = bcs if bcs is not None else BoundaryConditions(mesh)
        self.mode = FACE
        self.picked_face: Face = None
        self.picked_node: int = None
        self._tri_face = np.zeros(len(mesh.boundary_triangles), dtype=int)
        for f in self.faces:
            self._tri_face[f.tri_ids] = f.id

    # ---------- picking ----------
    def set_mode(self, mode: str):
        if mode not in (FACE, FLAT, POINT):
            raise ValueError("mode must be 'face', 'flat' or 'point'")
        self.mode = mode
        self.clear_pick()

    def clear_pick(self):
        self.picked_face = None
        self.picked_node = None

    def pick_triangle(self, tri_id: int, point) -> str:
        """A click landed on surface triangle `tri_id` (index in mesh.boundary_triangles) at `point`."""
        tris = self.mesh.boundary_triangles
        if not 0 <= tri_id < len(tris):
            raise ValueError("that is not a surface triangle")
        self.clear_pick()
        if self.mode in (FACE, FLAT):
            fid = int(self._tri_face[tri_id])
            face = next(f for f in self.faces if f.id == fid)
            if self.mode == FLAT:
                face = flat_region(self.mesh, tri_id, parent=face)
                if len(face.tri_ids) == len(next(f for f in self.faces if f.id == fid).tri_ids):
                    face.label = ""                     # the whole face is flat: it is just "face N"
            self.picked_face = face
        else:
            # nearest of the triangle's 6 nodes: corners and mid-side nodes are all real nodes
            nodes6 = self.mesh.boundary_tri6[tri_id]
            d = np.linalg.norm(self.mesh.nodes[nodes6] - np.asarray(point, float), axis=1)
            self.picked_node = int(nodes6[np.argmin(d)])
        return self.pick_text

    def pick_point(self, point) -> str:
        """Same as pick_triangle, but finds the triangle from a 3D point on the surface (for scripts/tests)."""
        return self.pick_triangle(self._triangle_at(np.asarray(point, float)), point)

    def pick_ray(self, origin, direction) -> str:
        """A click, as a line from the camera through the mouse: picks the first surface triangle it hits.
        This is what the window calls; it needs no graphics library, so it is tested directly."""
        hit = self.ray_hit(origin, direction)
        if hit is None:
            self.clear_pick()
            return "Nothing there: click on the part"
        return self.pick_triangle(*hit)

    def ray_hit(self, origin, direction):
        """(triangle index, 3D point) of the nearest surface triangle hit by the ray, or None."""
        return ray_triangles(origin, direction, self.mesh.nodes, self.mesh.boundary_triangles)

    def _triangle_at(self, p) -> int:
        tris = self.mesh.boundary_triangles
        a, b, c = (self.mesh.nodes[tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        plane_dist = np.abs(np.einsum("ij,ij->i", n, p - a))
        # barycentric inside test of the point projected onto each triangle's plane
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        u = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        eps = 1e-9
        span = np.linalg.norm(self.mesh.nodes.max(0) - self.mesh.nodes.min(0))
        inside = (u >= -eps) & (w >= -eps) & (u + w <= 1 + eps) & (plane_dist < 1e-6 * span)
        if not inside.any():
            raise ValueError("that point is not on the surface of the part")
        cand = np.flatnonzero(inside)
        return int(cand[np.argmin(plane_dist[cand])])

    @property
    def pick_text(self) -> str:
        if self.picked_face is not None:
            f = self.picked_face
            return f"{f.title[0].upper() + f.title[1:]}  ({f.direction}, {f.area:.6g} mm\u00b2)"
        if self.picked_node is not None:
            x, y, z = self.mesh.nodes[self.picked_node]
            return f"Point: node {self.picked_node}  at ({x:g}, {y:g}, {z:g})"
        return "Nothing selected: click on the part"

    def _selection(self) -> Selection:
        if self.picked_face is not None:
            return self.picked_face.selection
        if self.picked_node is not None:
            return Selection([self.picked_node], f"node {self.picked_node}")
        raise ValueError("Click a face (or a point) on the part first.")

    def _where(self) -> str:
        return self.picked_face.title if self.picked_face is not None else f"node {self.picked_node}"

    # ---------- applying ----------
    def _commit(self, make) -> BCItem:
        item = make()
        try:
            self.bcs.build()                       # reject conflicts straight away
        except ValueError:
            self.bcs.remove(item.id)
            raise
        return item

    def apply_fixed(self, dirs: str = "xyz") -> BCItem:
        """The picked face/point cannot move in the directions given ('xyz' = fully fixed)."""
        if not dirs:
            raise ValueError("Tick at least one direction (x, y or z) to fix.")
        sel, where = self._selection(), self._where()
        return self._commit(lambda: self.bcs.fix(sel, dirs, label=f"Fixed ({' '.join(dirs)}): {where}"))

    def apply_displacement(self, x=None, y=None, z=None) -> BCItem:
        """Move the picked face/point by a set distance (mm) in the directions given; None = left free."""
        vals = {"x": x, "y": y, "z": z}
        if all(v is None for v in vals.values()):
            raise ValueError("Give a displacement in at least one direction.")
        sel, where = self._selection(), self._where()
        text = ", ".join(f"{k}={_fmt(v)}" for k, v in vals.items() if v is not None)
        return self._commit(lambda: self.bcs.constrain(sel, **vals, label=f"Displacement {text} mm: {where}"))

    def apply_force(self, force) -> BCItem:
        """Face: this is the TOTAL force (N) spread over the face. Point: the force on that node."""
        sel, where = self._selection(), self._where()
        fx, fy, fz = (float(v) for v in force)
        text = f"({_fmt(fx)}, {_fmt(fy)}, {_fmt(fz)}) N"
        if self.picked_face is not None:
            return self._commit(lambda: self.bcs.face_force(sel, (fx, fy, fz), label=f"Total force {text}: {where}"))
        return self._commit(lambda: self.bcs.point_force(sel, (fx, fy, fz), label=f"Point force {text}: {where}"))

    def apply_pressure(self, p: float) -> BCItem:
        """Pressure (MPa) on the picked face. Positive pushes into the part."""
        if self.picked_face is None:
            raise ValueError("Pressure needs a face. Switch to 'Face' and click a face.")
        sel, where = self._selection(), self._where()
        return self._commit(lambda: self.bcs.pressure(sel, float(p), label=f"Pressure {_fmt(p)} MPa: {where}"))

    def remove(self, item_id: int):
        self.bcs.remove(item_id)

    def clear(self):
        self.bcs.clear()

    # ---------- status ----------
    def warnings(self) -> list:
        return self.bcs.check()

    def totals_text(self) -> str:
        built = self.bcs.build()
        total = built.f.reshape(-1, 3).sum(axis=0)
        return (f"{len(self.bcs.items)} conditions \u2022 {len(built.fixed_dofs)} fixed dofs \u2022 "
                f"total force ({total[0]:.6g}, {total[1]:.6g}, {total[2]:.6g}) N")
