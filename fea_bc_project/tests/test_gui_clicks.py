"""Real-window test: simulated mouse clicks on the Qt window.

Skipped unless you ask for it (it opens a window, so it needs a display):
    Windows (PowerShell):  $env:FEA_BC_GUI_TEST=1; python -m pytest tests/test_gui_clicks.py -q
    Mac / Linux:           FEA_BC_GUI_TEST=1 python -m pytest tests/test_gui_clicks.py -q
(on a machine with no screen: xvfb-run -a env FEA_BC_GUI_TEST=1 python -m pytest tests/test_gui_clicks.py -q)
"""
import os
import pathlib
import numpy as np
import pytest

pytest.importorskip("pyvistaqt")
pytest.importorskip("qtpy")
if not os.environ.get("FEA_BC_GUI_TEST"):
    pytest.skip("set FEA_BC_GUI_TEST=1 to run the window test", allow_module_level=True)

import vtk
from qtpy import QtWidgets, QtTest
from qtpy.QtCore import Qt, QPoint
from fea_bc import load_mesh
from fea_bc.session import PickerSession
from fea_bc.picker import PickerWindow

MESH = pathlib.Path(__file__).resolve().parents[1] / "examples" / "meshes" / "l_bracket.npz"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(app):
    w = PickerWindow(PickerSession(load_mesh(MESH)))
    w.show()
    for _ in range(8):
        app.processEvents()
    yield w
    w.close()


def pump(app, n=6):
    for _ in range(n):
        app.processEvents()


def click_world(app, win, world):
    c = vtk.vtkCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*world)
    x, y = c.GetComputedDoubleDisplayValue(win.plotter.renderer)
    widget = win.plotter.interactor
    QtTest.QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, QPoint(int(round(x)), int(round(widget.height() - y))))
    pump(app)


def test_click_face_fix_and_click_face_force(app, win):
    faces = {f.id: f for f in win.session.faces}
    click_world(app, win, faces[3].center)                         # free end, visible from the start camera
    assert win.session.picked_face.id == 3
    win.type_combo.setCurrentIndex(2)
    win.force_spins["z"].setValue(-500.0)
    win.apply_button.click(); pump(app)

    win.plotter.camera_position = [(-70, -80, 70), (30, 8, 5), (0, 0, 1)]
    win.plotter.render(); pump(app)
    click_world(app, win, faces[1].center)                         # the wall, now facing the camera
    assert win.session.picked_face.id == 1
    win.type_combo.setCurrentIndex(0)
    win.apply_button.click(); pump(app)

    dofs, values, f = win.session.bcs.build()
    assert len(dofs) == 45 and (values == 0).all()
    assert np.allclose(f.reshape(-1, 3).sum(axis=0), (0, 0, -500))
    assert win.session.warnings() == []


def test_dragging_to_rotate_does_not_select(app, win):
    f = win.session.faces[7]                                       # top face
    c = vtk.vtkCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*f.center)
    x, y = c.GetComputedDoubleDisplayValue(win.plotter.renderer)
    widget = win.plotter.interactor
    a = QPoint(int(x), int(widget.height() - y)); b = QPoint(int(x) + 60, int(widget.height() - y) + 30)
    QtTest.QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, a)
    QtTest.QTest.mouseMove(widget, b); pump(app)
    QtTest.QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, b); pump(app)
    assert win.session.picked_face is None and win.session.picked_node is None


def test_point_mode_click_and_force(app, win):
    win.point_radio.setChecked(True); pump(app)
    corner = np.array([60.0, 10.0, 10.0])                          # top corner of the free end, visible at start
    click_world(app, win, corner)
    assert win.session.picked_node is not None
    assert np.linalg.norm(win.session.mesh.nodes[win.session.picked_node] - corner) < 5.01   # a nearby mesh corner
    win.type_combo.setCurrentIndex(2)
    win.force_spins["y"].setValue(-50.0)
    win.apply_button.click(); pump(app)
    assert np.allclose(win.session.bcs.build().f.reshape(-1, 3).sum(axis=0), (0, -50, 0))


def test_export_writes_arrays(app, win, tmp_path):
    faces = {f.id: f for f in win.session.faces}
    click_world(app, win, faces[3].center)
    win.type_combo.setCurrentIndex(0)
    win.apply_button.click(); pump(app)
    win.export(str(tmp_path / "bc.npz"))
    d = np.load(tmp_path / "bc.npz")
    assert set(d.files) == {"fixed_dofs", "fixed_values", "f"} and len(d["fixed_dofs"]) == 27
