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

COLORS = {"constraint": "#2f6fdf", "point_force": "#d62728", "face_force": "#ff5a1f",
          "traction": "#ff8c00", "pressure": "#2e8b57"}
FACE_COLORS = ["#c9d6e8", "#f2dcc3", "#e9c9ca", "#cfe3e1", "#cfe5cb", "#f3ebc4", "#dccfe3", "#f7dde0",
               "#d9e4c7", "#e6d3c3"]


def rgba(hex_color, alpha=1.0):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [alpha]


def setup_geometry(bcs: BoundaryConditions, arrow_fraction: float = 0.15) -> list:
    """Drawable pieces for every boundary condition: a list of dicts with
    id, kind, color, label, points (node xyz), tri_ids (surface triangles to tint, or None),
    arrows (origins, vectors) or None. The longest arrow is `arrow_fraction` of the part size."""
    mesh = bcs.mesh
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    forces = {it.id: bcs.item_force(it).reshape(-1, 3) for it in bcs.items if it.kind != "constraint"}
    biggest = max([np.linalg.norm(v, axis=1).max() for v in forces.values()] + [0.0])
    pieces = []
    for it in bcs.items:
        piece = {"id": it.id, "kind": it.kind, "color": COLORS[it.kind], "label": it.label,
                 "points": mesh.nodes[it.selection.node_ids], "tri_ids": None, "arrows": None}
        if it.kind != "point_force":
            ids = it.selection.triangle_ids(mesh)
            piece["tri_ids"] = ids if len(ids) else None
        if it.kind != "constraint" and biggest > 0:
            fv = forces[it.id]
            nz = np.flatnonzero(np.linalg.norm(fv, axis=1) > 0)
            piece["arrows"] = (mesh.nodes[nz], fv[nz] / biggest * span * arrow_fraction)
        pieces.append(piece)
    return pieces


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
                                         edgeColor=(0.35, 0.35, 0.35, 0.5), glOptions="opaque")
            self.addItem(self.surface)
            self._outline = None
            self._overlays = []
            self._press = None
            self.reset_camera()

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
            """Draw every triangle edge (off by default: on a big part they hide the colours)."""
            self.surface.opts["drawEdges"] = bool(on)
            self.surface.update()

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

        def add_arrows(self, origins, vectors, color):
            """A line for each load, ending at the node it acts on, with a dot at the tip."""
            tips = np.asarray(origins, float)
            tails = tips - np.asarray(vectors, float)
            segs = np.empty((2 * len(tips), 3))
            segs[0::2], segs[1::2] = tails, tips
            line = gl.GLLinePlotItem(pos=segs, color=rgba(color), width=2.5, mode="lines", antialias=True)
            self.addItem(line)
            self._overlays.append(line)
            self.add_points(tips, color, size=6)

        def add_label(self, xyz, text, color="#000000"):
            item = gl.GLTextItem(pos=np.asarray(xyz, float), text=text, color=QtGui.QColor(color))
            self.addItem(item)
            self._overlays.append(item)

        def draw_pieces(self, pieces):
            for p in pieces:
                self.add_points(p["points"], p["color"])
                if p["arrows"] is not None:
                    self.add_arrows(*p["arrows"], p["color"])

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
