"""Click-to-apply boundary conditions in a 3D window.

    python -m fea_bc.picker path/to/mesh.npz            (.npz with nodes + elements, or .vtu / .vtk / .msh)
    python -m fea_bc.picker mesh.npz --out bcs.npz      (also saves fixed_dofs / fixed_values / f on close)

From Python:   bcs = run(mesh)      # opens the window, returns the BoundaryConditions when it is closed

Needs:  pip install PySide6 pyvistaqt pyvista
"""
import sys
import numpy as np

try:
    from qtpy import QtWidgets, QtCore
    from pyvistaqt import QtInteractor
    import vtk
except ImportError as e:                                       # pragma: no cover
    raise ImportError("The click window needs:  pip install PySide6 pyvistaqt pyvista") from e

from .mesh import Mesh
from .model import BoundaryConditions
from .session import PickerSession, FACE, POINT
from .viz import surface_polydata, setup_geometry, draw_pieces
from .io import load_mesh, save_bc_arrays

BASE_COLORS = ["#c9d6e8", "#f2dcc3", "#e9c9ca", "#cfe3e1", "#cfe5cb", "#f3ebc4", "#dccfe3", "#f7dde0"]
TINTS = {"constraint": "#7fa8ff", "point_force": "#ff9a76", "face_force": "#ff9a76",
         "traction": "#ff9a76", "pressure": "#7fd08c"}
PICKED = "#ffd60a"
CLICK_PIXELS = 4          # moving the mouse more than this between press and release = rotating, not clicking


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _spin(suffix, lo=-1e9, hi=1e9, decimals=3):
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    box.setMinimumWidth(110)
    return box


class PickerWindow(QtWidgets.QMainWindow):
    def __init__(self, session: PickerSession, title="Boundary conditions: click a face"):
        super().__init__()
        self.session = session
        self.setWindowTitle(title)
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        self.plotter = QtInteractor(central)
        layout.addWidget(self.plotter.interactor, 1)
        layout.addWidget(self._build_panel(), 0)
        self.setCentralWidget(central)
        self.resize(1300, 780)
        self._overlay_names = []
        self._press = None
        self._setup_scene()
        self._install_click_handler()
        self.refresh()

    # ------------------------------------------------------------------ panel
    def _build_panel(self):
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(370)
        col = QtWidgets.QVBoxLayout(panel)

        pick_box = QtWidgets.QGroupBox("1. Click on the part to select")
        pick_l = QtWidgets.QVBoxLayout(pick_box)
        row = QtWidgets.QHBoxLayout()
        self.face_radio = QtWidgets.QRadioButton("Face")
        self.point_radio = QtWidgets.QRadioButton("Point")
        self.face_radio.setChecked(True)
        self.face_radio.toggled.connect(self._mode_changed)
        row.addWidget(self.face_radio)
        row.addWidget(self.point_radio)
        row.addStretch(1)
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
            c = QtWidgets.QCheckBox(f"{d.upper()}"); s = _spin(" mm", decimals=4)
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

        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(QtCore.Qt.RichText)
        col.addWidget(self.status_label)

        row = QtWidgets.QHBoxLayout()
        export = QtWidgets.QPushButton("Save for solver\u2026"); export.clicked.connect(self._export_dialog)
        close = QtWidgets.QPushButton("Close"); close.clicked.connect(self.close)
        row.addWidget(export); row.addWidget(close)
        col.addLayout(row)

        self.message_label = QtWidgets.QLabel("Click a face of the part. Drag to rotate, scroll to zoom.")
        self.message_label.setWordWrap(True)
        col.addWidget(self.message_label)
        self._type_changed()
        return panel

    # ------------------------------------------------------------------ 3D scene
    def _setup_scene(self):
        mesh = self.session.mesh
        self._base_rgb = np.zeros((len(mesh.boundary_triangles), 3), dtype=np.uint8)
        for f in self.session.faces:
            self._base_rgb[f.tri_ids] = _rgb(BASE_COLORS[(f.id - 1) % len(BASE_COLORS)])
        self.surface = surface_polydata(mesh)
        self.surface.cell_data["rgb"] = self._base_rgb.copy()
        self.base_actor = self.plotter.add_mesh(
            self.surface, scalars="rgb", rgb=True, show_edges=True, edge_color="#777777",
            line_width=0.6, name="base", show_scalar_bar=False)
        self.plotter.add_axes()
        self.plotter.view_isometric()

    def _recolor(self):
        mesh, s = self.session.mesh, self.session
        rgb = self._base_rgb.copy()
        for item in s.bcs.items:
            ids = item.selection.triangle_ids(mesh) if item.kind != "point_force" else []
            if len(ids):
                rgb[ids] = _rgb(TINTS[item.kind])
        if s.picked_face is not None:
            rgb[s.picked_face.tri_ids] = _rgb(PICKED)
        self.surface.cell_data["rgb"] = rgb
        self.surface.Modified()

    def _draw_overlays(self):
        for name in self._overlay_names:
            self.plotter.remove_actor(name, render=False)
        pieces = setup_geometry(self.session.bcs)
        self._overlay_names = draw_pieces(self.plotter, pieces, prefix="bc", tint_faces=False)
        if self.session.picked_node is not None:
            import pyvista as pv
            self.plotter.add_mesh(pv.PolyData(self.session.mesh.nodes[[self.session.picked_node]]),
                                  color=PICKED, point_size=18, render_points_as_spheres=True,
                                  name="pickpoint", reset_camera=False)
            self._overlay_names.append("pickpoint")

    # ------------------------------------------------------------------ clicking
    def _install_click_handler(self):
        self._picker = vtk.vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._picker.PickFromListOn()
        self._picker.AddPickList(self.base_actor)
        iren = self.plotter.iren
        iren.add_observer("LeftButtonPressEvent", self._on_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_release)

    def _mouse_position(self):
        return self.plotter.iren.interactor.GetEventPosition()      # (x, y) in pixels, origin bottom-left

    def _on_press(self, _obj, _event):
        self._press = self._mouse_position()

    def _on_release(self, _obj, _event):
        if self._press is None:
            return
        px, py = self._press
        x, y = self._mouse_position()
        self._press = None
        if (x - px) ** 2 + (y - py) ** 2 > CLICK_PIXELS ** 2:
            return                                              # the mouse moved: that was a rotation
        self.click_at(x, y)

    def click_at(self, x, y):
        """A click at screen pixel (x, y) (origin bottom-left, as VTK reports it)."""
        if self._picker.Pick(x, y, 0, self.plotter.renderer) and self._picker.GetCellId() >= 0:
            self.handle_pick(self._picker.GetCellId(), self._picker.GetPickPosition())
        else:
            self.session.clear_pick()
            self._say("Nothing there. Click on the part.")
            self.refresh()

    def handle_pick(self, tri_id, point):
        self._say(self.session.pick_triangle(int(tri_id), point))
        self.refresh()

    # ------------------------------------------------------------------ actions
    def _mode_changed(self):
        self.session.set_mode(FACE if self.face_radio.isChecked() else POINT)
        self._say("Click a face." if self.session.mode == FACE else
                  "Click near a corner of the mesh to pick that point.")
        self.refresh()

    def _type_changed(self):
        self.pages.setCurrentIndex(self.type_combo.currentIndex())
        self._update_force_label()

    def _update_force_label(self):
        self.force_label.setText("TOTAL force on the whole face (spread over its area)."
                                 if self.session.mode == FACE else "Force on the selected point.")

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
        self.session.remove(row.data(QtCore.Qt.UserRole))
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
            entry.setData(QtCore.Qt.UserRole, item.id)
            self.list.addItem(entry)
        warnings = s.warnings()
        lines = [s.totals_text()] + [f'<span style="color:#b26a00;">\u26a0 {w}</span>' for w in warnings]
        if not warnings:
            lines.append('<span style="color:#2e7d32;">\u2713 Setup looks complete.</span>')
        self.status_label.setText("<br>".join(lines))
        self._recolor()
        self._draw_overlays()
        self.plotter.render()

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)


def run(mesh: Mesh, bcs: BoundaryConditions = None, title="Boundary conditions: click a face"):
    """Open the window on `mesh`. Blocks until it is closed, then returns the BoundaryConditions."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = PickerWindow(PickerSession(mesh, bcs), title)
    window.show()
    app.exec()
    return window.session.bcs


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Click faces to add boundary conditions to a mesh.")
    ap.add_argument("mesh", help="mesh file: .npz (nodes + elements), .vtu, .vtk, or .msh (needs meshio)")
    ap.add_argument("--out", help="save fixed_dofs, fixed_values, f to this .npz when the window is closed")
    args = ap.parse_args(argv)
    bcs = run(load_mesh(args.mesh))
    if args.out:
        save_bc_arrays(bcs.build(), args.out)
        print("saved", args.out)
    print(bcs.summary())


if __name__ == "__main__":
    main()
