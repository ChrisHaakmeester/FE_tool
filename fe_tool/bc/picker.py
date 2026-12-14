"""Click-to-apply boundary conditions in a 3D window.

    python -m fe_tool.bc.picker part.inp                 (the .inp the mesher wrote)
    python -m fe_tool.bc.picker part.inp --out bcs.npz   (also saves fixed_dofs / fixed_values / f on close)

From Python:   bcs = run(mesh)      # opens the window, returns the BoundaryConditions when it is closed

Needs:  pip install PySide6-Essentials pyqtgraph PyOpenGL
"""
import sys

import numpy as np

try:
    from PySide6 import QtWidgets, QtCore, QtGui
except ImportError as e:                                       # pragma: no cover
    raise ImportError("The click window needs:  pip install PySide6-Essentials pyqtgraph PyOpenGL") from e

from fe_tool.mesh import TetMesh as Mesh
from .model import BoundaryConditions
from .session import PickerSession, FACE, FLAT, POINT
from .viz import MeshView, setup_geometry, face_colors, face_groups, qt_app, SMOOTH, NODAL
from .io import load_mesh, save_bc_arrays

TINTS = {"constraint": "#7fa8ff", "point_force": "#ff9a76", "face_force": "#ff9a76",
         "traction": "#ff9a76", "pressure": "#7fd08c"}
USER_ROLE = QtCore.Qt.ItemDataRole.UserRole


def check_icon(color="#2e7d32", size=64) -> QtGui.QIcon:
    """A green tick, drawn (no image file needed)."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtGui.QPen(QtGui.QColor(color), size * 0.15, QtCore.Qt.PenStyle.SolidLine,
                        QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline([QtCore.QPointF(size * 0.18, size * 0.54), QtCore.QPointF(size * 0.42, size * 0.76),
                    QtCore.QPointF(size * 0.84, size * 0.26)])
    p.end()
    return QtGui.QIcon(pix)


def _spin(suffix, lo=-1e9, hi=1e9, decimals=3):
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    box.setMinimumWidth(110)
    return box


class PickerWindow(QtWidgets.QMainWindow):
    closed = QtCore.Signal()                                    # the window was closed

    def __init__(self, session: PickerSession, title="Boundary conditions: click a face"):
        super().__init__()
        self.session = session
        self.setWindowTitle(title)
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        self.view = MeshView(session.mesh)
        self.view.clicked.connect(self.click_at)
        self.view.set_outlines(face_groups(session.mesh, session.faces))
        layout.addWidget(self.view, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(self._build_panel())
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setFixedWidth(395)
        layout.addWidget(scroll, 0)
        self.setCentralWidget(central)
        self.resize(1300, 820)
        self.refresh()

    def closeEvent(self, ev):
        super().closeEvent(ev)
        self.closed.emit()

    # ------------------------------------------------------------------ panel
    def _build_panel(self):
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(370)
        col = QtWidgets.QVBoxLayout(panel)

        pick_box = QtWidgets.QGroupBox("1. Click on the part to select")
        pick_l = QtWidgets.QVBoxLayout(pick_box)
        row = QtWidgets.QHBoxLayout()
        self.face_radio = QtWidgets.QRadioButton("Face")
        self.flat_radio = QtWidgets.QRadioButton("Flat area")
        self.flat_radio.setToolTip("Only the flat part you click, e.g. a beam tip that blends into a rounded corner")
        self.point_radio = QtWidgets.QRadioButton("Point")
        self.face_radio.setChecked(True)
        for radio in (self.face_radio, self.flat_radio, self.point_radio):
            radio.toggled.connect(self._mode_changed)
            row.addWidget(radio)
        row.addStretch(1)
        pick_l.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.edges_check = QtWidgets.QCheckBox("Show mesh")
        self.edges_check.toggled.connect(self.view.show_mesh_edges)
        row.addWidget(self.edges_check)
        row.addStretch(1)
        reset = QtWidgets.QPushButton("Reset view")
        reset.clicked.connect(self.view.reset_camera)
        row.addWidget(reset)
        pick_l.addLayout(row)
        self.pick_label = QtWidgets.QLabel()
        self.pick_label.setWordWrap(True)
        self.pick_label.setStyleSheet("font-weight: bold;")
        pick_l.addWidget(self.pick_label)
        col.addWidget(pick_box)

        cond_box = QtWidgets.QGroupBox("2. What happens to the selection")
        cond_l = QtWidgets.QVBoxLayout(cond_box)
        self.type_combo = QtWidgets.QComboBox()
        self.type_combo.addItems(["Fixed support", "Prescribed displacement", "Force", "Pressure"])
        self.type_combo.currentIndexChanged.connect(self._type_changed)
        cond_l.addWidget(self.type_combo)
        self.pages = QtWidgets.QStackedWidget()
        cond_l.addWidget(self.pages)

        page = QtWidgets.QWidget(); pl = QtWidgets.QVBoxLayout(page); pl.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.fix_checks = {}
        for d in "xyz":
            c = QtWidgets.QCheckBox(d.upper()); c.setChecked(True)
            self.fix_checks[d] = c; row.addWidget(c)
        row.addStretch(1)
        pl.addLayout(row)
        hint = QtWidgets.QLabel("Ticked directions cannot move. Untick one to let the selection slide in it.")
        hint.setWordWrap(True); pl.addWidget(hint)
        self.pages.addWidget(page)

        page = QtWidgets.QWidget(); form = QtWidgets.QFormLayout(page); form.setContentsMargins(0, 0, 0, 0)
        self.disp_checks, self.disp_spins = {}, {}
        for d in "xyz":
            c = QtWidgets.QCheckBox(d.upper()); s = _spin(" mm", decimals=4)
            s.setEnabled(False); c.toggled.connect(s.setEnabled)
            self.disp_checks[d], self.disp_spins[d] = c, s
            form.addRow(c, s)
        form.addRow(QtWidgets.QLabel("Tick a direction to push it by that distance."))
        self.pages.addWidget(page)

        page = QtWidgets.QWidget(); form = QtWidgets.QFormLayout(page); form.setContentsMargins(0, 0, 0, 0)
        self.force_label = QtWidgets.QLabel()
        self.force_label.setWordWrap(True)
        form.addRow(self.force_label)
        self.force_spins = {d: _spin(" N") for d in "xyz"}
        for d in "xyz":
            form.addRow(f"F{d}", self.force_spins[d])
        self.pages.addWidget(page)

        page = QtWidgets.QWidget(); form = QtWidgets.QFormLayout(page); form.setContentsMargins(0, 0, 0, 0)
        self.pressure_spin = _spin(" MPa", decimals=4)
        form.addRow("Pressure", self.pressure_spin)
        form.addRow(QtWidgets.QLabel("Positive pushes INTO the part. Faces only."))
        self.pages.addWidget(page)

        self.apply_button = QtWidgets.QPushButton("Apply to selection")
        self.apply_button.clicked.connect(self._apply)
        cond_l.addWidget(self.apply_button)
        col.addWidget(cond_box)

        list_box = QtWidgets.QGroupBox("Applied")
        list_l = QtWidgets.QVBoxLayout(list_box)
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(120)
        list_l.addWidget(self.list)
        row = QtWidgets.QHBoxLayout()
        delete = QtWidgets.QPushButton("Delete selected"); delete.clicked.connect(self._delete)
        clear = QtWidgets.QPushButton("Clear all"); clear.clicked.connect(self._clear_all)
        row.addWidget(delete); row.addWidget(clear)
        list_l.addLayout(row)
        col.addWidget(list_box, 1)

        show_box = QtWidgets.QGroupBox("Arrows and labels")
        form = QtWidgets.QFormLayout(show_box)
        self.style_combo = QtWidgets.QComboBox()
        self.style_combo.addItem("Smooth: spread evenly over the face", SMOOTH)
        self.style_combo.addItem("At each node: the nodal forces", NODAL)
        self.style_combo.setToolTip("Smooth shows the load per area, so an even load looks even.\n"
                                    "At each node shows the forces the solver gets (10-node faces put "
                                    "them on the mid-side nodes only, so it looks patchy).")
        form.addRow("Show", self.style_combo)
        self.count_spin = QtWidgets.QSpinBox()
        self.count_spin.setRange(1, 1000)
        self.count_spin.setValue(40)
        self.count_spin.setToolTip("About how many arrows (or support markers) per condition (Smooth only).")
        form.addRow("Arrows per load", self.count_spin)
        self.size_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.size_slider.setRange(1, 40)
        self.size_slider.setValue(6)
        self.size_label = QtWidgets.QLabel()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.size_slider, 1)
        row.addWidget(self.size_label)
        form.addRow("Arrow length", row)
        self.labels_check = QtWidgets.QCheckBox("Show values next to the arrows")
        self.labels_check.setChecked(True)
        form.addRow(self.labels_check)
        self.axes_check = QtWidgets.QCheckBox("Show X Y Z axes")
        self.axes_check.setChecked(True)
        form.addRow(self.axes_check)
        self.style_combo.currentIndexChanged.connect(self._display_changed)
        self.count_spin.valueChanged.connect(self._display_changed)
        self.size_slider.valueChanged.connect(self._display_changed)
        self.labels_check.toggled.connect(self._display_changed)
        self.axes_check.toggled.connect(self._display_changed)
        col.addWidget(show_box)

        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        col.addWidget(self.status_label)

        row = QtWidgets.QHBoxLayout()
        export = QtWidgets.QPushButton("Save for solver…"); export.clicked.connect(self._export_dialog)
        close = QtWidgets.QPushButton(check_icon(), "Close"); close.clicked.connect(self.close)
        close.setIconSize(QtCore.QSize(18, 18))
        close.setToolTip("Close this window. The conditions are kept.")
        self.close_button = close
        row.addWidget(export); row.addWidget(close)
        col.addLayout(row)

        self.message_label = QtWidgets.QLabel("Click a face of the part. Drag to rotate, scroll to zoom.")
        self.message_label.setWordWrap(True)
        col.addWidget(self.message_label)
        self._type_changed()
        return panel

    # ------------------------------------------------------------------ clicking
    def click_at(self, x, y):
        """A click at widget pixel (x, y), origin top-left."""
        self._say(self.session.pick_ray(*self.view.ray_at(x, y)))
        self.refresh()

    def click_world(self, xyz):
        """Click wherever 3D point xyz is drawn on screen (for tests and scripted demos)."""
        self.click_at(*self.view.screen_point(xyz))

    # ------------------------------------------------------------------ actions
    def _mode_changed(self, checked=True):
        if not checked:
            return                                  # the radio being switched off; its partner handles it
        mode = FACE if self.face_radio.isChecked() else FLAT if self.flat_radio.isChecked() else POINT
        self.session.set_mode(mode)
        self._say({FACE: "Click a face: the whole face is selected.",
                   FLAT: "Click a flat area: only the flat part around the click is selected.",
                   POINT: "Click near a node of the mesh to pick that point."}[mode])
        self.refresh()

    def _type_changed(self):
        self.pages.setCurrentIndex(self.type_combo.currentIndex())
        self._update_force_label()

    def _update_force_label(self):
        self.force_label.setText("Force on the selected point." if self.session.mode == POINT
                                 else "TOTAL force on the whole selection (spread over its area).")

    def _apply(self):
        s, kind = self.session, self.type_combo.currentIndex()
        try:
            if kind == 0:
                item = s.apply_fixed("".join(d for d in "xyz" if self.fix_checks[d].isChecked()))
            elif kind == 1:
                item = s.apply_displacement(**{d: (self.disp_spins[d].value() if self.disp_checks[d].isChecked()
                                                   else None) for d in "xyz"})
            elif kind == 2:
                item = s.apply_force([self.force_spins[d].value() for d in "xyz"])
            else:
                item = s.apply_pressure(self.pressure_spin.value())
        except ValueError as e:
            self._say(str(e), error=True)
            return
        s.clear_pick()
        self._say(f"Added: {item.label}")
        self.refresh()

    def _delete(self):
        row = self.list.currentItem()
        if row is None:
            self._say("Select an entry in the list first.", error=True)
            return
        self.session.remove(row.data(USER_ROLE))
        self._say("Deleted.")
        self.refresh()

    def _clear_all(self):
        self.session.clear()
        self._say("Cleared all conditions.")
        self.refresh()

    def _export_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save for the solver", "boundary_conditions.npz", "NumPy file (*.npz)")
        if path:
            self.export(path)

    def export(self, path):
        save_bc_arrays(self.session.bcs.build(), path)
        self._say(f"Saved fixed_dofs, fixed_values and f to {path}")

    # ------------------------------------------------------------------ display
    def _display_changed(self, *_):
        self.count_spin.setEnabled(self.style_combo.currentData() == SMOOTH)
        self.view.show_axes = self.axes_check.isChecked()
        self.refresh()

    def _say(self, text, error=False):
        self.message_label.setText(text)
        self.message_label.setStyleSheet("color: #b00020;" if error else "")

    def refresh(self):
        s = self.session
        self._update_force_label()
        self.pick_label.setText(s.pick_text)
        self.apply_button.setEnabled(s.picked_face is not None or s.picked_node is not None)
        self.list.clear()
        for item in s.bcs.items:
            entry = QtWidgets.QListWidgetItem(item.label)
            entry.setData(USER_ROLE, item.id)
            self.list.addItem(entry)
        warnings = s.warnings()
        lines = [s.totals_text()] + [f'<span style="color:#b26a00;">⚠ {w}</span>' for w in warnings]
        if not warnings:
            lines.append('<span style="color:#2e7d32;">✓ Setup looks complete.</span>')
        self.status_label.setText("<br>".join(lines))
        picked = s.picked_face.tri_ids if s.picked_face is not None else None
        self.view.set_face_colors(face_colors(s.mesh, s.faces, s.bcs, TINTS, picked))
        self.view.clear_overlays()
        self.size_label.setText(f"{self.size_slider.value()}% of part")
        self.view.draw_pieces(setup_geometry(s.bcs, arrow_fraction=self.size_slider.value() / 100.0,
                                             style=self.style_combo.currentData(),
                                             arrows_per_load=self.count_spin.value()),
                              labels=self.labels_check.isChecked())
        if s.picked_node is not None:
            self.view.add_points(s.mesh.nodes[[s.picked_node]], "#ffd60a", size=16)


def run(mesh: Mesh, bcs: BoundaryConditions = None, title="Boundary conditions: click a face"):
    """Open the window on `mesh`. Blocks until it is closed, then returns the BoundaryConditions."""
    app = qt_app()
    window = PickerWindow(PickerSession(mesh, bcs), title)
    window.show()
    app.exec()
    return window.session.bcs


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Click faces to add boundary conditions to a mesh.")
    ap.add_argument("mesh", help="the .inp file the mesher wrote (or an .npz with nodes and Tet10 elements)")
    ap.add_argument("--out", help="save fixed_dofs, fixed_values, f to this .npz when the window is closed")
    args = ap.parse_args(argv)
    bcs = run(load_mesh(args.mesh))
    if args.out:
        save_bc_arrays(bcs.build(), args.out)
        print("saved", args.out)
    print(bcs.summary())


if __name__ == "__main__":
    main()
