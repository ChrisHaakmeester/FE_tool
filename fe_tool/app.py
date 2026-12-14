"""FE_tool main window: STL -> mesh -> supports and loads -> material -> solve -> von Mises results.

    python -m fe_tool
"""
from __future__ import annotations

import os
import sys
import traceback

from PySide6 import QtCore, QtWidgets

from fe_tool.bc.picker import PickerWindow
from fe_tool.bc.session import PickerSession
from fe_tool.bc.viz import qt_app
from fe_tool.gui.import_dialog import ImportDialog
from fe_tool.gui.results_view import ResultsWindow
from fe_tool.materials import Material, MaterialError, load_presets
from fe_tool.solver import SolverError, solve

CUSTOM = "Custom (type the values)"


class Worker(QtCore.QThread):
    """Runs fn(log) off the GUI thread so the window stays responsive while meshing or solving."""
    log = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.log.emit))
        except (SolverError, MaterialError, ValueError, OSError) as err:
            self.failed.emit(str(err))
        except Exception:                                           # pragma: no cover
            self.failed.emit(traceback.format_exc())


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FE_tool: 3D linear static stress (Tet10)")
        self.mesh = None
        self.mesh_name = ""
        self.session = None
        self.picker = None
        self.results = []
        self.worker = None
        self.presets = list(load_presets().values())

        central = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(central)

        box = QtWidgets.QGroupBox("1. Part")
        row = QtWidgets.QHBoxLayout(box)
        self.import_button = QtWidgets.QPushButton("Import STL...")
        self.import_button.clicked.connect(self.import_stl)
        self.open_button = QtWidgets.QPushButton("Open mesh (.inp)...")
        self.open_button.clicked.connect(self.open_mesh)
        self.part_label = QtWidgets.QLabel("No part yet.")
        row.addWidget(self.import_button)
        row.addWidget(self.open_button)
        row.addWidget(self.part_label, 1)
        col.addWidget(box)

        box = QtWidgets.QGroupBox("2. Supports and loads")
        row = QtWidgets.QHBoxLayout(box)
        self.bc_button = QtWidgets.QPushButton("Set supports and loads...")
        self.bc_button.clicked.connect(self.edit_bcs)
        self.bc_label = QtWidgets.QLabel("")
        self.bc_label.setWordWrap(True)
        row.addWidget(self.bc_button)
        row.addWidget(self.bc_label, 1)
        col.addWidget(box)

        box = QtWidgets.QGroupBox("3. Material")
        grid = QtWidgets.QGridLayout(box)
        self.material_combo = QtWidgets.QComboBox()
        self.material_combo.addItems([m.name for m in self.presets] + [CUSTOM])
        self.material_combo.currentIndexChanged.connect(self._material_changed)
        self.E_edit, self.nu_edit, self.yield_edit = (QtWidgets.QLineEdit() for _ in range(3))
        for edit in (self.E_edit, self.nu_edit, self.yield_edit):
            edit.textEdited.connect(self._material_edited)
        grid.addWidget(self.material_combo, 0, 0, 1, 6)
        for i, (text, edit) in enumerate([("E (MPa)", self.E_edit), ("Poisson's ratio", self.nu_edit),
                                          ("Yield strength (MPa)", self.yield_edit)]):
            grid.addWidget(QtWidgets.QLabel(text), 1, 2 * i)
            grid.addWidget(edit, 1, 2 * i + 1)
        col.addWidget(box)

        box = QtWidgets.QGroupBox("4. Solve")
        row = QtWidgets.QHBoxLayout(box)
        self.solve_button = QtWidgets.QPushButton("Solve")
        self.solve_button.clicked.connect(self.run_solve)
        self.solve_label = QtWidgets.QLabel("")
        row.addWidget(self.solve_button)
        row.addWidget(self.solve_label, 1)
        col.addWidget(box)

        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setReadOnly(True)
        col.addWidget(self.log_box, 1)
        self.setCentralWidget(central)
        self.resize(820, 640)
        self._material_changed()
        self._update_state()

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.log_box.appendPlainText(text)

    def _busy(self, busy: bool):
        for w in (self.import_button, self.open_button, self.bc_button, self.solve_button):
            w.setEnabled(not busy)
        if not busy:
            self._update_state()

    def _update_state(self):
        has_mesh = self.mesh is not None
        self.bc_button.setEnabled(has_mesh)
        self.solve_button.setEnabled(has_mesh)
        if not has_mesh:
            self.bc_label.setText("Import a part first.")
            return
        bcs = self.session.bcs
        warnings = self.session.warnings()
        text = f"{len(bcs.items)} condition(s)."
        if warnings:
            text += " " + " ".join(f"⚠ {w}" for w in warnings)
        self.bc_label.setText(text)

    def _run(self, fn, on_done, what):
        self._busy(True)
        self.worker = Worker(fn, self)
        self.worker.log.connect(self.log)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(lambda msg: self._failed(what, msg))
        self.worker.finished.connect(lambda: self._busy(False))
        self.worker.start()

    def _failed(self, what, msg):
        self.log(f"ERROR: {msg}")
        QtWidgets.QMessageBox.warning(self, f"{what} failed", msg)

    # ------------------------------------------------------------------ step 1
    def import_stl(self):
        dialog = ImportDialog(self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        v = dialog.values()
        self.log(f"Meshing {v['stl']} (STL in {v['stl_unit']}, element size {v['size']:g} mm)")

        def work(log):
            from fe_tool.mesher import run, read_inp
            run(v["stl"], v["size"], v["stl_unit"], "mm", v["out_path"], v["angle"], log=log)
            return read_inp(v["out_path"])

        self._run(work, lambda mesh: self.set_mesh(mesh, os.path.basename(v["out_path"])), "Meshing")

    def open_mesh(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open mesh", "", "Abaqus input (*.inp)")
        if not path:
            return
        from fe_tool.mesher import read_inp
        try:
            mesh = read_inp(path)
        except Exception as err:
            self._failed("Opening the mesh", str(err))
            return
        if mesh.units not in ("mm", ""):
            self._failed("Opening the mesh", f"This mesh is in {mesh.units}; the solver needs mm. "
                                             "Import the STL again (choose its unit; the mesh is written in mm).")
            return
        self.set_mesh(mesh, os.path.basename(path))

    def set_mesh(self, mesh, name):
        if self.picker is not None:
            self.picker.close()
            self.picker = None
        self.mesh, self.mesh_name = mesh, name
        self.session = PickerSession(mesh)
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        d = hi - lo
        self.part_label.setText(f"{name}: {d[0]:.5g} x {d[1]:.5g} x {d[2]:.5g} mm, "
                                f"{mesh.n_nodes} nodes, {mesh.n_elements} elements")
        self.log(f"Loaded {name}: {mesh.n_nodes} nodes, {mesh.n_elements} Tet10 elements, "
                 f"{len(self.session.faces)} faces")
        self._update_state()

    # ------------------------------------------------------------------ step 2
    def edit_bcs(self):
        if self.picker is None:
            self.picker = PickerWindow(self.session, f"Supports and loads: {self.mesh_name}")
            self.picker.closed.connect(self._update_state)
        self.picker.show()
        self.picker.raise_()
        self.picker.activateWindow()

    # ------------------------------------------------------------------ step 3
    def _material_changed(self):
        i = self.material_combo.currentIndex()
        if i < len(self.presets):
            m = self.presets[i]
            self.E_edit.setText(f"{m.E:g}")
            self.nu_edit.setText(f"{m.nu:g}")
            self.yield_edit.setText(f"{m.yield_strength:g}")

    def _material_edited(self):
        i = self.material_combo.currentIndex()
        if i < len(self.presets):
            m = self.presets[i]
            if (self.E_edit.text(), self.nu_edit.text(), self.yield_edit.text()) != \
                    (f"{m.E:g}", f"{m.nu:g}", f"{m.yield_strength:g}"):
                self.material_combo.blockSignals(True)
                self.material_combo.setCurrentIndex(len(self.presets))
                self.material_combo.blockSignals(False)

    def material(self) -> Material:
        i = self.material_combo.currentIndex()
        if i < len(self.presets):
            return self.presets[i]
        return Material("Custom", E=self.E_edit.text(), nu=self.nu_edit.text(),
                        yield_strength=self.yield_edit.text())

    # ------------------------------------------------------------------ step 4
    def run_solve(self):
        try:
            material = self.material()
        except MaterialError as err:
            self._failed("Material", str(err))
            return
        mesh, bcs = self.mesh, self.session.bcs
        self.log(f"Solving with {material.name}...")
        self.solve_label.setText("Solving...")

        def work(log):
            return solve(mesh, material, bcs)

        def done(result):
            self.solve_label.setText(f"Max von Mises {result.max_von_mises:.4g} MPa, "
                                     f"safety factor {result.safety_factor:.3g}")
            self.log(result.summary())
            window = ResultsWindow(result, f"Results: {self.mesh_name}, {material.name}")
            window.show()
            self.results.append(window)

        self._run(work, done, "Solving")
        self.worker.failed.connect(lambda msg: self.solve_label.setText(""))


def error_log_path() -> str:
    folder = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "FE_tool")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "error_log.txt")


def report_error(exc_type, exc, tb):
    """Show any unexpected error in a window and append it to error_log.txt, with the versions
    of Python and the libraries, so it can be sent to whoever fixes it."""
    import datetime
    import platform
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    versions = [f"Python {platform.python_version()} on {platform.platform()}"]
    for name in ("numpy", "PySide6", "pyqtgraph", "OpenGL", "gmsh"):
        try:
            module = __import__(name)
            versions.append(f"{name} {getattr(module, '__version__', '?')}")
        except Exception as err:                                    # pragma: no cover
            versions.append(f"{name}: {err}")
    report = f"--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n" + "\n".join(versions) + "\n" + text
    path = "(could not write the log)"
    try:
        path = error_log_path()
        with open(path, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    except OSError:
        pass
    sys.__stderr__ and sys.__stderr__.write(report)
    if QtWidgets.QApplication.instance() is not None:
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Critical, "FE_tool: unexpected error",
                                    f"Something went wrong:\n\n{exc}\n\nThe details were saved to\n{path}\n"
                                    "Please send that file along with what you clicked.")
        box.setDetailedText(report)
        box.exec()


def main():
    sys.excepthook = report_error
    app = qt_app()
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
