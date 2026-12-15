"""3D drawing of the mesh and its boundary conditions, with pyqtgraph's OpenGL view (inside Qt).

    setup_geometry(bcs)          -> what to draw for each condition (plain numpy, no graphics needed)
    MeshView(mesh)               -> a Qt widget: the part, rotatable, with ray_at(x, y) for clicking
    show_setup(bcs, faces=...)   -> open a window showing the part, its numbered faces and conditions

(PyVista/VTK is not used: Windows Smart App Control blocks its DLLs on some PCs.)
Mouse: left-drag rotates, right-drag or wheel zooms, middle-drag (or Ctrl+left) pans.
"""
import numpy as np

from fe_tool.mesh import TetMesh as Mesh
from .model import BoundaryConditions
from . import loads

COLORS = {"constraint": "#2f6fdf", "point_force": "#d62728", "face_force": "#ff5a1f",
          "traction": "#ff8c00", "pressure": "#2e8b57"}
FACE_COLORS = ["#c9d6e8", "#f2dcc3", "#e9c9ca", "#cfe3e1", "#cfe5cb", "#f3ebc4", "#dccfe3", "#f7dde0",
               "#d9e4c7", "#e6d3c3"]


def rgba(hex_color, alpha=1.0):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [alpha]


SMOOTH, NODAL = "smooth", "nodal"


def even_sample(points, area, n):
    """Indices of about `n` of `points` (e.g. triangle centres) spread evenly over a surface of total
    `area`: the points are binned in a grid of cubes of side sqrt(area / n), and in each occupied cube
    the point nearest its centre is kept."""
    points = np.asarray(points, float)
    if len(points) <= n or area <= 0:
        return np.arange(len(points))
    h = np.sqrt(area / n)
    lo = points.min(axis=0)
    cells = np.floor((points - lo) / h).astype(np.int64)
    dist = np.linalg.norm(points - (lo + (cells + 0.5) * h), axis=1)
    _, group = np.unique(cells, axis=0, return_inverse=True)
    group = group.ravel()
    order = np.lexsort((dist, group))
    first = np.flatnonzero(np.r_[True, group[order][1:] != group[order][:-1]])
    return np.sort(order[first])


def _fmt(v):
    return f"{v:.4g}"


def item_text(item) -> str:
    """Short label drawn next to a condition, e.g. 'F = 1000 N' or 'Fixed x, y, z'."""
    v = item.values
    if item.kind == "constraint":
        set_dirs = [d for d in "xyz" if v[d] is not None]
        if all(v[d] == 0 for d in set_dirs):
            return "Fixed " + ", ".join(set_dirs)
        return "u " + ", ".join(f"{d} = {_fmt(v[d])}" for d in set_dirs) + " mm"
    if item.kind in ("point_force", "face_force"):
        f = v["force"]
        each = " each" if item.kind == "point_force" and not v["split"] and len(item.selection) > 1 else ""
        return f"F = {_fmt(np.linalg.norm(f))} N{each} ({_fmt(f[0])}, {_fmt(f[1])}, {_fmt(f[2])})"
    if item.kind == "traction":
        return f"t = {_fmt(np.linalg.norm(v['traction']))} MPa"
    return f"p = {_fmt(v['p'])} MPa"


def _surface_tractions(bcs, item):
    """Triangles (T, 6), centres (T, 3), outward normals (T, 3), areas (T,), force per area (T, 3)."""
    mesh = bcs.mesh
    tris = item.selection.triangles(mesh)
    area, normal = loads.triangle_areas_and_normals(mesh.nodes, tris)
    centre = mesh.nodes[tris[:, :3]].mean(axis=1)
    if item.kind == "face_force":
        t = np.tile(item.values["force"] / area.sum(), (len(tris), 1))
    elif item.kind == "traction":
        t = np.tile(item.values["traction"], (len(tris), 1))
    else:
        t = -item.values["p"] * normal
    return tris, centre, normal, area, t


def setup_geometry(bcs: BoundaryConditions, arrow_fraction: float = 0.15, style: str = NODAL,
                   arrows_per_load: int = 40) -> list:
    """Drawable pieces for every boundary condition: a list of dicts with
    id, kind, color, label, text (short label), label_pos (where to draw it),
    points (marker xyz), tri_ids (surface triangles to tint, or None),
    arrows (tips, vectors) or None, head (arrow-head length, scalar or per arrow) or None.

    style NODAL : an arrow on every node with a force, its length in proportion to that nodal force
                  (the longest is `arrow_fraction` of the part size). Exactly what the solver gets,
                  but patchy: Tet10 faces put no force on corner nodes, only on mid-side nodes.
    style SMOOTH: about `arrows_per_load` arrows spread evenly over each loaded surface, showing the
                  load per area, so a uniform load looks uniform. Arrows are `arrow_fraction` of the
                  part size, but at most 6 x `arrow_fraction` of the loaded area's own size, so a
                  load on a small hole stays near the hole. Pulling loads start at the surface;
                  pushing loads end on it. Support markers are thinned out the same way."""
    mesh = bcs.mesh
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    L = span * arrow_fraction
    pieces = []
    if style == NODAL:
        forces = {it.id: bcs.item_force(it).reshape(-1, 3) for it in bcs.items if it.kind != "constraint"}
        biggest = max([np.linalg.norm(v, axis=1).max() for v in forces.values()] + [0.0])
    for it in bcs.items:
        pts = mesh.nodes[it.selection.node_ids]
        piece = {"id": it.id, "kind": it.kind, "color": COLORS[it.kind], "label": it.label,
                 "text": item_text(it), "label_pos": pts.mean(axis=0),
                 "points": pts, "tri_ids": None, "arrows": None, "head": None}
        if it.kind != "point_force":
            ids = it.selection.triangle_ids(mesh)
            piece["tri_ids"] = ids if len(ids) else None
        surface = it.kind in ("face_force", "traction", "pressure")
        if style == NODAL:
            if it.kind != "constraint" and biggest > 0:
                fv = forces[it.id]
                nz = np.flatnonzero(np.linalg.norm(fv, axis=1) > 0)
                piece["arrows"] = (mesh.nodes[nz], fv[nz] / biggest * L)
                piece["head"] = 0.2 * L
        elif surface:
            tris, centre, normal, area, t = _surface_tractions(bcs, it)
            k = even_sample(centre, area.sum(), arrows_per_load)
            mag = np.linalg.norm(t[k], axis=1)
            keep = mag > 0
            k, mag = k[keep], mag[keep]
            if len(k):
                extent = np.linalg.norm(np.ptp(pts, axis=0))
                Li = min(L, 6.0 * arrow_fraction * extent) if extent > 0 else L
                vec = t[k] / mag.max() * Li
                pulling = np.einsum("ij,ij->i", vec, normal[k]) > 0
                spacing = np.sqrt(area.sum() / len(k))
                head = min(0.3 * Li, 0.7 * spacing)
                base = centre[k] + 0.25 * head * normal[k]      # just off the surface, so loads along
                tips = np.where(pulling[:, None], base + vec, base)   # the face are not hidden in it
                piece["arrows"] = (tips, vec)
                piece["head"] = head
                tails = tips - vec
                piece["label_pos"] = tails.mean(axis=0) if not pulling.all() else tips.mean(axis=0)
        elif it.kind == "point_force":
            f = it.values["force"]
            if np.linalg.norm(f) > 0:
                vec = np.tile(f / np.linalg.norm(f) * 0.5 * L, (len(pts), 1))
                piece["arrows"] = (pts, vec)
                piece["head"] = 0.15 * L
                piece["label_pos"] = (pts - vec).mean(axis=0)
        else:                                                   # supports: thin out the markers
            if piece["tri_ids"] is not None:
                tris = it.selection.triangles(mesh)
                area, _ = loads.triangle_areas_and_normals(mesh.nodes, tris)
                centre = mesh.nodes[tris[:, :3]].mean(axis=1)
                piece["points"] = centre[even_sample(centre, area.sum(), arrows_per_load)]
        pieces.append(piece)
    return pieces


def arrow_heads(tips, directions, lengths, radii, segments=12):
    """Cones for arrow heads: vertices (A*(segments+2), 3) and triangles (A*2*segments, 3).
    Cone a has its point at tips[a], axis along unit directions[a]."""
    tips, u = np.asarray(tips, float), np.asarray(directions, float)
    A = len(tips)
    helper = np.where(np.abs(u[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    p1 = np.cross(u, helper)
    p1 /= np.linalg.norm(p1, axis=1)[:, None]
    p2 = np.cross(u, p1)
    ang = 2 * np.pi * np.arange(segments) / segments
    base = tips - np.asarray(lengths)[:, None] * u
    ring = base[:, None, :] + np.asarray(radii)[:, None, None] * (
        np.cos(ang)[None, :, None] * p1[:, None, :] + np.sin(ang)[None, :, None] * p2[:, None, :])
    verts = np.concatenate([tips[:, None], base[:, None], ring], axis=1).reshape(-1, 3)
    i = np.arange(segments)
    j = (i + 1) % segments
    one = np.concatenate([np.column_stack([np.zeros(segments, int), 2 + i, 2 + j]),       # sides
                          np.column_stack([np.ones(segments, int), 2 + j, 2 + i])])       # base
    faces = (one[None] + (segments + 2) * np.arange(A)[:, None, None]).reshape(-1, 3)
    return verts, faces


def _qt():
    try:
        from PySide6 import QtWidgets, QtCore, QtGui
        import pyqtgraph.opengl as gl
    except ImportError as e:                                             # pragma: no cover
        raise ImportError("The 3D view needs:  pip install PySide6-Essentials pyqtgraph PyOpenGL") from e
    return QtWidgets, QtCore, QtGui, gl


def qt_app():
    """The QApplication, created if needed. OpenGL contexts are shared so several 3D windows can
    open one after another (pyqtgraph caches its shader programs across windows)."""
    QtWidgets, QtCore, QtGui, gl = _qt()
    import sys
    app = QtWidgets.QApplication.instance()
    if app is None:
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        app = QtWidgets.QApplication(sys.argv)
    return app


def make_mesh_view_class():
    """MeshView is built on first use, so importing this module does not need Qt."""
    QtWidgets, QtCore, QtGui, gl = _qt()

    class MeshView(gl.GLViewWidget):
        """The part's outside surface; one colour per surface triangle. Emits clicked(x, y) for a
        click that was not a drag (so rotating never selects anything)."""
        clicked = QtCore.Signal(float, float)
        CLICK_PIXELS = 4

        def __init__(self, mesh: Mesh, parent=None):
            super().__init__(parent)
            self.mesh = mesh
            self.setBackgroundColor("w")
            lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
            self.span = float(np.linalg.norm(hi - lo))
            self.center = 0.5 * (lo + hi)
            self.tri = mesh.boundary_triangles
            # Lighting is done here, not by pyqtgraph's "shaded" shader (that one lights from behind the
            # camera, so faces turned towards you come out nearly black). Two-sided, from above-front-left.
            a, b, c = (mesh.nodes[self.tri[:, i]] for i in range(3))
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n, axis=1)[:, None]
            light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
            self._shade = 0.55 + 0.45 * np.abs(n @ light)
            self.surface = gl.GLMeshItem(vertexes=mesh.nodes, faces=self.tri,
                                         faceColors=np.tile(rgba("#c9d6e8"), (len(self.tri), 1)),
                                         smooth=False, shader=None, drawEdges=False,
                                         glOptions=self._surface_gl_options())
            self.addItem(self.surface)
            self._mesh_lines = None
            self.show_axes = True
            self._outline = None
            self._overlays = []
            self._press = None
            self.reset_camera()

        @staticmethod
        def _surface_gl_options():
            """Opaque, and pushed slightly away from the camera so lines drawn on the surface (mesh
            edges, face outlines) show cleanly instead of flickering half-hidden."""
            from OpenGL import GL
            return {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: False,
                    GL.GL_POLYGON_OFFSET_FILL: True, "glPolygonOffset": (1.0, 1.0)}

        # ---- coordinate axes (drawn in the bottom-left corner, turning with the part) ----
        AXES = [((1, 0, 0), "#d62728", "X"), ((0, 1, 0), "#2ca02c", "Y"), ((0, 0, 1), "#1f5fd6", "Z")]

        def paintGL(self, *args, **kwargs):
            super().paintGL(*args, **kwargs)
            if self.show_axes:
                self._paint_axes()

        def axes_screen(self, length=50.0, margin=65.0):
            """[(label, colour, (x0, y0), (x1, y1), depth)] of the corner axes, in widget pixels."""
            view = self.viewMatrix()
            ox, oy = margin, self.height() - margin
            out = []
            for axis, color, label in self.AXES:
                v = view.mapVector(QtGui.QVector3D(*axis))         # camera space: x right, y up, z out
                out.append((label, color, (ox, oy), (ox + length * v.x(), oy - length * v.y()), v.z()))
            return sorted(out, key=lambda a: a[4])                  # far axes first, near ones on top

        def _paint_axes(self):
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            font = p.font()
            font.setBold(True)
            font.setPointSizeF(font.pointSizeF() * 1.15)
            p.setFont(font)
            fm = p.fontMetrics()
            for label, color, (x0, y0), (x1, y1), _ in self.axes_screen():
                c = QtGui.QColor(color)
                p.setPen(QtGui.QPen(c, 3.5, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))
                dx, dy = x1 - x0, y1 - y0
                d = max((dx * dx + dy * dy) ** 0.5, 1e-9)
                tx, ty = x1 + 11 * dx / d, y1 + 11 * dy / d             # label just past the end
                p.drawText(QtCore.QPointF(tx - fm.horizontalAdvance(label) / 2, ty + fm.ascent() / 2 - 1), label)
            p.setPen(QtGui.QPen(QtGui.QColor("#333333"), 1))
            p.setBrush(QtGui.QColor("#333333"))
            p.drawEllipse(QtCore.QPointF(*self.axes_screen()[0][2]), 3, 3)
            p.end()

        # ---- camera ----
        def reset_camera(self):
            c = self.center
            self.setCameraPosition(pos=QtGui.QVector3D(*c), distance=1.15 * self.span, elevation=25, azimuth=-60)

        def _pv_matrix(self):
            """Projection x view matrix for the whole widget (logical pixels, as mouse events use)."""
            vp = (0, 0, max(self.width(), 1), max(self.height(), 1))
            return self.projectionMatrix(vp, vp) * self.viewMatrix()

        def ray_at(self, x, y):
            """Line from the camera through widget pixel (x, y) (origin top-left): (origin, direction)."""
            w, h = max(self.width(), 1), max(self.height(), 1)
            m = self._pv_matrix()
            inv, ok = m.inverted()
            ndc_x, ndc_y = 2.0 * x / w - 1.0, 1.0 - 2.0 * y / h
            near = inv.map(QtGui.QVector4D(ndc_x, ndc_y, -1.0, 1.0))
            far = inv.map(QtGui.QVector4D(ndc_x, ndc_y, 1.0, 1.0))
            near = np.array([near.x(), near.y(), near.z()]) / near.w()
            far = np.array([far.x(), far.y(), far.z()]) / far.w()
            return near, far - near

        def screen_point(self, xyz):
            """Widget pixel (x, y) (origin top-left) where 3D point xyz is drawn. For tests."""
            v = self._pv_matrix().map(QtGui.QVector4D(*map(float, xyz), 1.0))
            return ((v.x() / v.w() + 1) / 2 * self.width(), (1 - v.y() / v.w()) / 2 * self.height())

        # ---- clicks ----
        def mousePressEvent(self, ev):
            self._press = ev.position()
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            super().mouseReleaseEvent(ev)
            if self._press is not None and ev.button() == QtCore.Qt.MouseButton.LeftButton:
                d = ev.position() - self._press
                if d.x() ** 2 + d.y() ** 2 <= self.CLICK_PIXELS ** 2:
                    self.clicked.emit(ev.position().x(), ev.position().y())
            self._press = None

        # ---- drawing ----
        def set_face_colors(self, colors):
            """(K, 4) RGBA 0..1 for every surface triangle."""
            colors = np.array(colors, dtype=float)
            colors[:, :3] *= self._shade[:, None]
            self.surface.setMeshData(vertexes=self.mesh.nodes, faces=self.tri, faceColors=colors)

        def show_mesh_edges(self, on: bool):
            """Draw the element edges on the surface (off by default: on a big part they hide the colours)."""
            if self._mesh_lines is None:
                tri = self.tri
                edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]),
                                          axis=1), axis=0)
                self._mesh_lines = gl.GLLinePlotItem(pos=self.mesh.nodes[edges].reshape(-1, 3),
                                                     color=(0.15, 0.15, 0.15, 0.8), width=1.0,
                                                     mode="lines", antialias=True)
                self._mesh_lines.setGLOptions("translucent")
                self.addItem(self._mesh_lines)
            self._mesh_lines.setVisible(bool(on))

        def set_outlines(self, tri_group):
            """Dark lines where neighbouring surface triangles belong to different groups (faces)."""
            if self._outline is not None:
                self.removeItem(self._outline)
            tri = self.tri
            edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
            owner = np.tile(np.asarray(tri_group), 3)
            order = np.lexsort((edges[:, 1], edges[:, 0]))
            e, o = edges[order], owner[order]
            same_edge = np.all(e[1:] == e[:-1], axis=1)                 # each inside edge appears twice
            border = same_edge & (o[1:] != o[:-1])
            seg = self.mesh.nodes[e[1:][border]].reshape(-1, 3)
            self._outline = gl.GLLinePlotItem(pos=seg, color=(0.1, 0.1, 0.1, 1), width=1.5, mode="lines",
                                              antialias=True)
            self.addItem(self._outline)

        def clear_overlays(self):
            for item in self._overlays:
                self.removeItem(item)
            self._overlays = []

        def add_points(self, xyz, color, size=9):
            item = gl.GLScatterPlotItem(pos=np.asarray(xyz, float), color=rgba(color), size=size, pxMode=True)
            item.setGLOptions("translucent")
            self.addItem(item)
            self._overlays.append(item)

        def add_arrows(self, tips, vectors, color, width=2.0, head=None):
            """Arrows ending at `tips`, each `vectors` long: a line with a cone for the head.
            `head` is the cone length (default a quarter of each arrow, never more than the arrow)."""
            tips = np.asarray(tips, float)
            vectors = np.asarray(vectors, float)
            length = np.linalg.norm(vectors, axis=1)
            keep = length > 0
            tips, vectors, length = tips[keep], vectors[keep], length[keep]
            if not len(tips):
                return
            head = 0.25 * length if head is None else np.minimum(np.broadcast_to(head, length.shape), 0.6 * length)
            u = vectors / length[:, None]
            bases = tips - head[:, None] * u
            segs = np.empty((2 * len(tips), 3))
            segs[0::2], segs[1::2] = tips - vectors, bases
            line = gl.GLLinePlotItem(pos=segs, color=rgba(color), width=width, mode="lines", antialias=True)
            self.addItem(line)
            self._overlays.append(line)
            verts, faces = arrow_heads(tips, u, head, 0.35 * head)
            a, b, c = (verts[faces[:, i]] for i in range(3))
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
            light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
            colors = np.tile(rgba(color), (len(faces), 1))
            colors[:, :3] *= (0.5 + 0.5 * np.abs(n @ light))[:, None]
            cones = gl.GLMeshItem(vertexes=verts, faces=faces, faceColors=colors, smooth=False, shader=None,
                                  glOptions="opaque")
            self.addItem(cones)
            self._overlays.append(cones)

        def add_label(self, xyz, text, color="#000000"):
            item = gl.GLTextItem(pos=np.asarray(xyz, float), text=text, color=QtGui.QColor(color))
            self.addItem(item)
            self._overlays.append(item)

        def draw_pieces(self, pieces, labels=False):
            for p in pieces:
                self.add_points(p["points"], p["color"], size=7 if p["kind"] == "constraint" else 5)
                if p["arrows"] is not None:
                    self.add_arrows(*p["arrows"], p["color"], head=p.get("head"))
                if labels:
                    self.add_label(p["label_pos"], "  " + p["text"], p["color"])

    return MeshView


_MESH_VIEW = None


def MeshView(mesh: Mesh, parent=None):
    global _MESH_VIEW
    if _MESH_VIEW is None:
        _MESH_VIEW = make_mesh_view_class()
    return _MESH_VIEW(mesh, parent)


def face_colors(mesh: Mesh, faces: list, bcs: BoundaryConditions = None, tints=None, picked=None):
    """(K, 4) colour per surface triangle: each face its own pale colour, then condition tints, then the pick."""
    colors = np.tile(rgba(FACE_COLORS[0]), (len(mesh.boundary_triangles), 1))
    for f in faces:
        colors[f.tri_ids] = rgba(FACE_COLORS[(f.id - 1) % len(FACE_COLORS)])
    if bcs is not None:
        for p in setup_geometry(bcs):
            if p["tri_ids"] is not None:
                colors[p["tri_ids"]] = rgba((tints or {}).get(p["kind"], p["color"]))
    if picked is not None:
        colors[picked] = rgba("#ffd60a")
    return colors


def face_groups(mesh: Mesh, faces: list) -> np.ndarray:
    """(K,) face number of every surface triangle (0 = not in any face)."""
    group = np.zeros(len(mesh.boundary_triangles), dtype=int)
    for f in faces:
        group[f.tri_ids] = f.id
    return group


def show_setup(bcs: BoundaryConditions, faces: list = None, title="Boundary conditions", screenshot=None):
    """Open a window: the part with numbered faces, supports (blue dots) and loads (lines, tinted faces).
    With screenshot='file.png' it saves a picture instead of waiting for the window to be closed."""
    app = qt_app()
    view = MeshView(bcs.mesh)
    view.setWindowTitle(title)
    view.resize(1100, 700)
    view.set_face_colors(face_colors(bcs.mesh, faces or [], bcs))
    view.set_outlines(face_groups(bcs.mesh, faces or []))
    view.draw_pieces(setup_geometry(bcs))
    for f in faces or []:
        view.add_label(f.center + 0.03 * view.span * (f.normal if f.flat else 0), str(f.id))
    view.show()
    if screenshot:
        for _ in range(10):
            app.processEvents()
        view.grabFramebuffer().save(str(screenshot))
        view.close()
        return view
    app.exec()
    return view
