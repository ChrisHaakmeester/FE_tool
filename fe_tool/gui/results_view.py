"""Results window: von Mises stress (or another result) as colours on the deformed part.

    from fe_tool.gui.results_view import show_results
    show_results(result)                 # result from fe_tool.solver.solve; blocks until closed

The colour helpers at the top are plain numpy and are tested without a window.
Mouse: left-drag rotates, wheel zooms, middle-drag pans; a click reports the values at the nearest node.
"""
from __future__ import annotations

import html

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from fe_tool.bc.session import ray_triangles
from fe_tool.bc.viz import MeshView, qt_app
from fe_tool.mesh import TetMesh

# Rainbow from blue (low) to red (high): the usual FE contour colours (Abaqus, ANSYS).
SPECTRUM = ["#0000ff", "#005dff", "#00b9ff", "#00ffe8", "#00ff8b", "#00ff2e",
            "#2eff00", "#8bff00", "#e8ff00", "#ffb900", "#ff5d00", "#ff0000"]
_SPECTRUM_RGB = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in SPECTRUM])

# name -> (function of the Result giving one value per node, unit)
QUANTITIES = {
    "von Mises stress": (lambda r: r.von_mises, "MPa"),
    "Displacement magnitude": (lambda r: np.linalg.norm(r.displacement, axis=1), "mm"),
    "Displacement x": (lambda r: r.displacement[:, 0], "mm"),
    "Displacement y": (lambda r: r.displacement[:, 1], "mm"),
    "Displacement z": (lambda r: r.displacement[:, 2], "mm"),
    "Stress xx": (lambda r: r.stress[:, 0], "MPa"),
    "Stress yy": (lambda r: r.stress[:, 1], "MPa"),
    "Stress zz": (lambda r: r.stress[:, 2], "MPa"),
    "Stress yz": (lambda r: r.stress[:, 3], "MPa"),
    "Stress xz": (lambda r: r.stress[:, 4], "MPa"),
    "Stress xy": (lambda r: r.stress[:, 5], "MPa"),
}


def colormap(t) -> np.ndarray:
    """(..., 3) RGB 0..1 for values t in 0..1 (clipped), blue -> red."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0) * (len(SPECTRUM) - 1)
    i = np.minimum(t.astype(int), len(SPECTRUM) - 2)
    f = (t - i)[..., None]
    return (1 - f) * _SPECTRUM_RGB[i] + f * _SPECTRUM_RGB[i + 1]


def display_triangles(mesh: TetMesh) -> np.ndarray:
    """(4K, 3) node ids: each 6-node surface triangle split into 4 at its mid-side nodes, so the
    colours use the mid-side values too and the deformed shape bends between corners."""
    c0, c1, c2, m01, m12, m20 = mesh.boundary_tri6.T
    return np.concatenate([np.column_stack(t) for t in
                           [(c0, m01, m20), (m01, c1, m12), (m20, m12, c2), (m01, m12, m20)]])


def auto_scale(mesh: TetMesh, displacement: np.ndarray) -> float:
    """Deformation scale that draws the largest displacement at 10% of the part's size
    (2 significant figures). 0 if nothing moves."""
    umax = float(np.linalg.norm(displacement, axis=1).max())
    if umax == 0:
        return 0.0
    s = 0.1 * float(np.linalg.norm(np.ptp(mesh.nodes, axis=0))) / umax
    return float(f"{s:.2g}")


def nice_range(values) -> tuple[float, float]:
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax - vmin < 1e-12 * max(abs(vmax), 1.0):
        vmax = vmin + max(abs(vmin), 1.0) * 1e-6
    return vmin, vmax


# ---------------------------------------------------------------------------------------------
class ColorLegend(QtWidgets.QWidget):
    """Vertical colour bar with values, like an FE post-processor's legend."""
    TICKS = 9

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.vmin, self.vmax, self.title, self.note = 0.0, 1.0, "", ""

    def set_range(self, vmin, vmax, title, note=""):
        self.vmin, self.vmax, self.title, self.note = vmin, vmax, title, note
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        fm = p.fontMetrics()
        top, bottom = fm.height() * 2, self.height() - fm.height() * (2.5 if self.note else 1)
        bar = QtCore.QRectF(8, top, 26, bottom - top)
        grad = QtGui.QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for i, h in enumerate(SPECTRUM):
            grad.setColorAt(i / (len(SPECTRUM) - 1), QtGui.QColor(h))
        p.fillRect(bar, grad)
        p.setPen(QtGui.QColor("#333333"))
        p.drawRect(bar)
        bold = p.font()
        bold.setBold(True)
        p.setFont(bold)
        p.drawText(QtCore.QPointF(8, fm.height() * 1.2), self.title)
        p.setFont(self.font())
        for k in range(self.TICKS):
            frac = k / (self.TICKS - 1)
            y = bar.bottom() - frac * bar.height()
            value = self.vmin + frac * (self.vmax - self.vmin)
            p.drawLine(QtCore.QPointF(bar.right(), y), QtCore.QPointF(bar.right() + 5, y))
            p.drawText(QtCore.QPointF(bar.right() + 9, y + fm.ascent() / 2 - 1), f"{value:.4g}")
        if self.note:
            p.drawText(QtCore.QRectF(8, bottom + 4, self.width() - 10, fm.height() * 2),
                       QtCore.Qt.TextFlag.TextWordWrap, self.note)
        p.end()


class ResultsWindow(QtWidgets.QMainWindow):
    def __init__(self, result, title="Results"):
        super().__init__()
        self.result = result
        self.mesh = result.mesh
        self.tri = display_triangles(self.mesh)
        self.setWindowTitle(title)
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        self.view = MeshView(self.mesh)
        self.view.clicked.connect(self.click_at)
        layout.addWidget(self.view, 1)
        layout.addWidget(self._build_panel(), 0)
        self.setCentralWidget(central)
        self.resize(1300, 780)
        self._probe_node = None
        self.refresh()

    # ------------------------------------------------------------------ panel
    def _build_panel(self):
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(340)
        col = QtWidgets.QVBoxLayout(panel)

        self.summary_label = QtWidgets.QLabel(self._summary_html())
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        box = QtWidgets.QGroupBox("Summary")
        QtWidgets.QVBoxLayout(box).addWidget(self.summary_label)
        col.addWidget(box)

        box = QtWidgets.QGroupBox("Show")
        form = QtWidgets.QFormLayout(box)
        self.quantity = QtWidgets.QComboBox()
        self.quantity.addItems(list(QUANTITIES))
        self.quantity.currentIndexChanged.connect(self.refresh)
        form.addRow("Result", self.quantity)
        self.deformed = QtWidgets.QCheckBox("Deformed shape, scale x")
        self.deformed.setChecked(True)
        self.deformed.toggled.connect(self.refresh)
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setDecimals(3)
        self.scale.setRange(0.0, 1e12)
        self.scale.setValue(auto_scale(self.mesh, self.result.displacement))
        self.scale.setToolTip("Displacements are multiplied by this so they can be seen. "
                              "Auto draws the largest one at 10% of the part size. 1 = true size.")
        self.scale.valueChanged.connect(self.refresh)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.scale, 1)
        auto = QtWidgets.QPushButton("Auto")
        auto.clicked.connect(lambda: self.scale.setValue(auto_scale(self.mesh, self.result.displacement)))
        row.addWidget(auto)
        true = QtWidgets.QPushButton("True size")
        true.clicked.connect(lambda: self.scale.setValue(1.0))
        row.addWidget(true)
        form.addRow(self.deformed)
        form.addRow(row)
        col.addWidget(box)

        self.legend = ColorLegend()
        col.addWidget(self.legend, 1)

        self.probe_label = QtWidgets.QLabel("Click on the part to read the values there.")
        self.probe_label.setWordWrap(True)
        self.probe_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        col.addWidget(self.probe_label)

        row = QtWidgets.QHBoxLayout()
        reset = QtWidgets.QPushButton("Reset view")
        reset.clicked.connect(self.view.reset_camera)
        save = QtWidgets.QPushButton("Save results...")
        save.clicked.connect(self.save)
        row.addWidget(reset)
        row.addWidget(save)
        col.addLayout(row)
        return panel

    def _summary_html(self):
        r = self.result
        n = r.max_von_mises_node
        x, y, z = self.mesh.nodes[n]
        sf = r.safety_factor
        color = "#c62828" if sf < 1 else "#b26a00" if sf < 1.5 else "#2e7d32"
        R = r.reactions.sum(axis=0)
        lines = [
            f"<b>Max von Mises stress:</b> {r.max_von_mises:.4g} MPa<br>"
            f"&nbsp;&nbsp;at ({x:.4g}, {y:.4g}, {z:.4g}) mm",
            f"<b>Safety factor against yield:</b> <span style='color:{color};'><b>{sf:.3g}</b></span> "
            f"(yield {r.material.yield_strength:g} MPa)",
            f"<b>Max displacement:</b> {r.max_displacement:.4g} mm",
            f"<b>Material:</b> {html.escape(r.material.name)} (E {r.material.E:g} MPa, &nu; {r.material.nu:g})",
            f"<b>Reactions:</b> ({R[0]:.4g}, {R[1]:.4g}, {R[2]:.4g}) N",
            f"<b>Mesh:</b> {self.mesh.n_nodes} nodes, {self.mesh.n_elements} Tet10 elements",
        ]
        if sf < 1:
            lines.append("<span style='color:#c62828;'>The stress is above yield: the part yields, and "
                         "this linear model is not accurate beyond that.</span>")
        return "<br>".join(lines)

    # ------------------------------------------------------------------ drawing
    def current_values(self):
        fn, unit = QUANTITIES[self.quantity.currentText()]
        return fn(self.result), unit

    def displayed_nodes(self):
        s = self.scale.value() if self.deformed.isChecked() else 0.0
        return self.mesh.nodes + s * self.result.displacement

    def refresh(self):
        values, unit = self.current_values()
        vmin, vmax = nice_range(values)
        X = self.displayed_nodes()
        verts = X[self.tri].reshape(-1, 3)
        a, b, c = verts[0::3], verts[1::3], verts[2::3]
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
        shade = 0.6 + 0.4 * np.abs(n @ light)                       # same lighting as the BC window
        rgb = colormap((values[self.tri] - vmin) / (vmax - vmin)) * shade[:, None, None]
        colors = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,))], axis=2).reshape(-1, 4)
        self.view.surface.setMeshData(vertexes=verts, faces=np.arange(len(verts)).reshape(-1, 3),
                                      vertexColors=colors)
        name = self.quantity.currentText()
        note = ""
        if name == "von Mises stress":
            sy = self.result.material.yield_strength
            note = f"Yield strength {sy:g} MPa" + (" (above the top of the scale)" if sy > vmax else "")
        self.legend.set_range(vmin, vmax, f"{name} ({unit})", note)
        self.view.clear_overlays()
        k = int(np.argmax(np.abs(values)))
        self.view.add_points(X[[k]], "#000000", size=12)
        self.view.add_label(X[k], f"  max {values[k]:.4g} {unit}" if values[k] >= 0 else f"  min {values[k]:.4g} {unit}")
        if self._probe_node is not None:
            self.view.add_points(X[[self._probe_node]], "#ff00ff", size=14)

    # ------------------------------------------------------------------ clicks
    def click_at(self, x, y):
        origin, direction = self.view.ray_at(x, y)
        self.probe_ray(origin, direction)

    def probe_ray(self, origin, direction) -> str:
        """Report the values at the surface node nearest to where the ray hits the drawn part."""
        X = self.displayed_nodes()
        hit = ray_triangles(origin, direction, X, self.tri)
        if hit is None:
            self._probe_node = None
            text = "Nothing there: click on the part."
        else:
            i, point = hit
            ids = self.tri[i]
            node = int(ids[np.argmin(np.linalg.norm(X[ids] - point, axis=1))])
            self._probe_node = node
            r = self.result
            x, y, z = self.mesh.nodes[node]
            u = r.displacement[node]
            s = r.stress[node]
            text = (f"<b>Node {node}</b> at ({x:.4g}, {y:.4g}, {z:.4g}) mm<br>"
                    f"von Mises {r.von_mises[node]:.4g} MPa<br>"
                    f"Displacement ({u[0]:.4g}, {u[1]:.4g}, {u[2]:.4g}) mm, |u| {np.linalg.norm(u):.4g} mm<br>"
                    f"Stress xx {s[0]:.4g}, yy {s[1]:.4g}, zz {s[2]:.4g}<br>"
                    f"&nbsp;&nbsp;yz {s[3]:.4g}, xz {s[4]:.4g}, xy {s[5]:.4g} MPa")
        self.probe_label.setText(text)
        self.refresh()
        return text

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save results", "results.npz",
                                                        "numpy archive (*.npz)")
        if path:
            self.result.save(path)


def show_results(result, title="Results"):
    """Open the results window. Blocks until it is closed."""
    app = qt_app()
    window = ResultsWindow(result, title)
    window.show()
    app.exec()
    return window
