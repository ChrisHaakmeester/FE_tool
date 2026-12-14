"""The first step: choose an STL file and the unit it was saved in, then mesh it.

STL files carry no units: the same numbers can mean mm, inches or metres. The dialog shows the
part's size in the chosen unit (and in mm) so a wrong choice is obvious before meshing. The mesh is
always written in mm, because the solver works in mm, N and MPa.
The last unit chosen is remembered for next time.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6 import QtCore, QtWidgets

from fe_tool.mesher.stl_to_inp import (UNITS, StlError, check_stl, stl_bounds, suggest_element_size,
                                       units_warning)

UNIT_CHOICES = [("mm", "mm (millimetres)"), ("cm", "cm (centimetres)"), ("m", "m (metres)"),
                ("in", "in (inches)"), ("ft", "ft (feet)")]
ELEMENTS_PER_CUBE = 7          # Tet10 elements per (element size)^3 of volume, measured on the beams
SETTINGS = ("FE_tool", "FE_tool")


class ImportDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, stl_path: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Import STL")
        self.setMinimumWidth(620)
        self.settings = QtCore.QSettings(*SETTINGS)
        self._volume = None            # STL volume in STL units^3
        self._dims = None              # bounding box size in STL units

        form = QtWidgets.QFormLayout(self)
        self.path_edit = QtWidgets.QLineEdit(stl_path)
        self.path_edit.editingFinished.connect(self._file_changed)
        browse = QtWidgets.QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        form.addRow("STL file", row)

        self.unit_combo = QtWidgets.QComboBox()
        for key, text in UNIT_CHOICES:
            self.unit_combo.addItem(text, key)
        saved = self.settings.value("stl_unit", "mm")
        self.unit_combo.setCurrentIndex(max(0, [k for k, _ in UNIT_CHOICES].index(saved)
                                            if saved in UNITS else 0))
        self.unit_combo.setToolTip("STL files have no units. Pick the unit the CAD program exported in.")
        self.unit_combo.currentIndexChanged.connect(self._update)
        form.addRow("The STL is in", self.unit_combo)

        self.size_label = QtWidgets.QLabel("Choose a file")
        self.size_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("Part size", self.size_label)
        self.warning_label = QtWidgets.QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #b26a00;")
        form.addRow("", self.warning_label)

        self.size_spin = QtWidgets.QDoubleSpinBox()
        self.size_spin.setDecimals(3)
        self.size_spin.setRange(0.001, 1e7)
        self.size_spin.setSuffix(" mm")
        self.size_spin.setValue(5.0)
        self.size_spin.setToolTip("Target edge length of the elements. Smaller = more accurate, slower.")
        self.size_spin.valueChanged.connect(self._update_estimate)
        self.estimate_label = QtWidgets.QLabel("")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.size_spin)
        row.addWidget(self.estimate_label, 1)
        form.addRow("Element size", row)

        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(1.0, 90.0)
        self.angle_spin.setValue(40.0)
        self.angle_spin.setSuffix(" deg")
        self.angle_spin.setToolTip("Edges sharper than this split the surface into separate faces "
                                   "(the faces you click to apply loads).")
        form.addRow("Face split angle", self.angle_spin)

        self.out_edit = QtWidgets.QLineEdit()
        out_browse = QtWidgets.QPushButton("Browse...")
        out_browse.clicked.connect(self._browse_out)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.out_edit, 1)
        row.addWidget(out_browse)
        form.addRow("Save mesh as", row)
        form.addRow("", QtWidgets.QLabel("The mesh is always written in mm (the solver uses mm, N, MPa)."))

        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.mesh_button = self.buttons.addButton("Mesh", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self._file_changed()

    # ------------------------------------------------------------------ actions
    def _browse(self):
        start = os.path.dirname(self.path_edit.text()) or self.settings.value("stl_dir", "")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose an STL file", start,
                                                        "STL files (*.stl *.STL);;All files (*)")
        if path:
            self.set_stl(path)

    def _browse_out(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save mesh as", self.out_edit.text(),
                                                        "Abaqus input (*.inp)")
        if path:
            self.out_edit.setText(path)

    def set_stl(self, path: str):
        self.path_edit.setText(path)
        self._file_changed()

    def set_unit(self, unit: str):
        self.unit_combo.setCurrentIndex([k for k, _ in UNIT_CHOICES].index(unit))

    @property
    def unit(self) -> str:
        return self.unit_combo.currentData()

    def _file_changed(self):
        path = self.path_edit.text().strip()
        self._volume = self._dims = None
        self.warning_label.setStyleSheet("color: #b26a00;")
        if not path:
            self._update()
            return
        try:
            if not os.path.isfile(path):
                raise StlError(f"File not found: {path}")
            _, self._volume = check_stl(path)          # also refuses open or broken surfaces
            lo, hi = stl_bounds(path)
            self._dims = hi - lo
            self.out_edit.setText(os.path.splitext(path)[0] + ".inp")
        except (StlError, OSError, ValueError) as err:
            self.warning_label.setStyleSheet("color: #c62828;")
            self.warning_label.setText(str(err))
        self._update()

    def _update(self):
        ok = self._dims is not None
        self.mesh_button.setEnabled(ok)
        if not ok:
            self.size_label.setText("Choose a file" if not self.path_edit.text().strip() else "-")
            if self._volume is None and not self.warning_label.text():
                self.warning_label.setText("")
            self.estimate_label.setText("")
            return
        u = self.unit
        d = self._dims
        mm = d * UNITS[u] / UNITS["mm"]
        text = f"{d[0]:.5g} x {d[1]:.5g} x {d[2]:.5g} {u}"
        if u != "mm":
            text += f"   =   {mm[0]:.5g} x {mm[1]:.5g} x {mm[2]:.5g} mm"
        self.size_label.setText(text)
        self.warning_label.setText(units_warning(mm, "mm") or "")
        self.size_spin.setValue(suggest_element_size(mm))
        self._update_estimate()

    def _update_estimate(self):
        if self._volume is None:
            self.estimate_label.setText("")
            return
        vol_mm3 = self._volume * (UNITS[self.unit] / UNITS["mm"]) ** 3
        n = ELEMENTS_PER_CUBE * vol_mm3 / self.size_spin.value() ** 3
        slow = "  (slow: try a larger size)" if n > 60000 else ""
        self.estimate_label.setText(f"roughly {n:,.0f} elements{slow}")

    def accept(self):
        self.settings.setValue("stl_unit", self.unit)
        self.settings.setValue("stl_dir", os.path.dirname(self.path_edit.text()))
        super().accept()

    def values(self) -> dict:
        """What run() in the mesher needs: stl, size (mm), stl_unit, out_path, angle."""
        return {"stl": self.path_edit.text().strip(), "stl_unit": self.unit, "size": self.size_spin.value(),
                "angle": self.angle_spin.value(),
                "out_path": self.out_edit.text().strip() or os.path.splitext(self.path_edit.text())[0] + ".inp"}
