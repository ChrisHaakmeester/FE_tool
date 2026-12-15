"""Real-window test: simulated mouse clicks on the Qt window (pyqtgraph 3D view).

Skipped unless you ask for it (it opens a window, so it needs a display):
    Windows (PowerShell):  $env:FEA_BC_GUI_TEST=1; python -m pytest tests/test_bc_gui_clicks.py -q
    Git Bash / Mac / Linux: FEA_BC_GUI_TEST=1 python -m pytest tests/test_bc_gui_clicks.py -q
"""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
pytest.importorskip("PySide6")
if not os.environ.get("FEA_BC_GUI_TEST"):
    pytest.skip("set FEA_BC_GUI_TEST=1 to run the window test", allow_module_level=True)

from PySide6 import QtWidgets, QtTest, QtCore

from fe_tool.bc.picker import PickerWindow
from fe_tool.bc.session import PickerSession
from fe_tool.sample_meshes import l_bracket

ROOT = Path(__file__).resolve().parents[1]
LEFT = QtCore.Qt.MouseButton.LeftButton
NOMOD = QtCore.Qt.KeyboardModifier.NoModifier


@pytest.fixture(scope="module")
def app():
    from fe_tool.bc.viz import qt_app
    return qt_app()


@pytest.fixture(scope="module")
def modified_beam(tmp_path_factory):
    pytest.importorskip("gmsh")
    from fe_tool.mesher.stl_to_inp import run
    from fe_tool.bc import load_mesh
    out = tmp_path_factory.mktemp("gui")
    _, inp = run(str(ROOT / "examples" / "stl" / "Modified_Beam.STL"), 100, "mm", "mm",
                 str(out / "m.inp"), log=lambda *a: None)
    return load_mesh(inp)


def pump(app, n=8):
    for _ in range(n):
        app.processEvents()


def open_window(app, mesh):
    w = PickerWindow(PickerSession(mesh))
    w.show()
    pump(app)
    return w


def mouse_click(app, win, xyz):
    """A real mouse press + release where 3D point xyz is drawn."""
    x, y = win.view.screen_point(xyz)
    QtTest.QTest.mouseClick(win.view, LEFT, NOMOD, QtCore.QPoint(int(round(x)), int(round(y))))
    pump(app)


def test_click_face_fix_and_click_face_force(app):
    win = open_window(app, l_bracket())
    try:
        faces = {f.id: f for f in win.session.faces}
        mouse_click(app, win, faces[8].center)                     # top face (+z), visible from the start camera
        assert win.session.picked_face.id == 8
        win.type_combo.setCurrentIndex(2)
        win.force_spins["z"].setValue(-500.0)
        win.apply_button.click(); pump(app)

        mouse_click(app, win, faces[3].center)                     # free end at x = 60 (faces the camera)
        assert win.session.picked_face.id == 3
        win.type_combo.setCurrentIndex(0)
        win.apply_button.click(); pump(app)

        dofs, values, f = win.session.bcs.build()
        assert len(dofs) == 3 * len(faces[3].node_ids) and (values == 0).all()
        assert np.allclose(f.reshape(-1, 3).sum(axis=0), (0, 0, -500))
        assert "Under-constrained" not in " ".join(win.session.warnings())
    finally:
        win.close()


def test_dragging_to_rotate_does_not_select(app):
    win = open_window(app, l_bracket())
    try:
        x, y = win.view.screen_point(win.session.faces[7].center)
        a, b = QtCore.QPoint(int(x), int(y)), QtCore.QPoint(int(x) + 60, int(y) + 30)
        QtTest.QTest.mousePress(win.view, LEFT, NOMOD, a)
        QtTest.QTest.mouseMove(win.view, b); pump(app)
        QtTest.QTest.mouseRelease(win.view, LEFT, NOMOD, b); pump(app)
        assert win.session.picked_face is None and win.session.picked_node is None
    finally:
        win.close()


def test_point_mode_click_and_force(app):
    win = open_window(app, l_bracket())
    try:
        win.point_radio.setChecked(True); pump(app)
        corner = np.array([60.0, 0.0, 10.0])                       # top corner of the free end, facing the camera
        mouse_click(app, win, corner - (0.3, -0.3, 0.0))
        assert win.session.picked_node is not None
        assert np.linalg.norm(win.session.mesh.nodes[win.session.picked_node] - corner) < 2.6
        win.type_combo.setCurrentIndex(2)
        win.force_spins["y"].setValue(-50.0)
        win.apply_button.click(); pump(app)
        assert np.allclose(win.session.bcs.build().f.reshape(-1, 3).sum(axis=0), (0, -50, 0))
    finally:
        win.close()


def test_modified_beam_clamp_root_and_load_flat_tip(app, modified_beam, tmp_path):
    """The assignment setup, by mouse: clamp face 1 (x = 0), load just the flat tip end."""
    win = open_window(app, modified_beam)
    try:
        win.view.setCameraPosition(azimuth=180, elevation=10)      # look at the root end (x = 0) head on
        pump(app)
        mouse_click(app, win, (0.0, 500.0, 75.0))
        assert win.session.picked_face.direction == "-x"
        win.type_combo.setCurrentIndex(0)
        win.apply_button.click(); pump(app)

        win.view.setCameraPosition(azimuth=0, elevation=10)        # look at the tip end (x = 10000) head on
        pump(app)
        win.flat_radio.setChecked(True); pump(app)
        mouse_click(app, win, (10000.0, 80.0, 75.0))
        assert win.session.picked_face.direction == "+x"
        assert "flat area" in win.session.picked_face.title
        win.type_combo.setCurrentIndex(2)
        win.force_spins["z"].setValue(-1000.0)
        win.apply_button.click(); pump(app)

        built = win.session.bcs.build()
        assert np.allclose(built.f.reshape(-1, 3).sum(axis=0), (0, 0, -1000))
        assert win.session.warnings() == []
        win.export(str(tmp_path / "bc.npz"))
        assert set(np.load(tmp_path / "bc.npz").files) == {"fixed_dofs", "fixed_values", "f"}
        win.view.grabFramebuffer().save(str(tmp_path / "screen.png"))
    finally:
        win.close()


def test_display_options(app):
    from PySide6 import QtGui
    from fe_tool.bc import select_plane
    from fe_tool.bc.viz import NODAL
    session = PickerSession(l_bracket())
    m = session.mesh
    session.bcs.fix(select_plane(m, "x", 0.0))
    session.bcs.face_force(select_plane(m, "x", 60.0), (0, 0, -100.0))
    w = PickerWindow(session)
    w.show()
    app.processEvents()
    # Show mesh really draws the element edges, and hides them again
    assert w.view._mesh_lines is None
    w.edges_check.setChecked(True)
    assert w.view._mesh_lines is not None and w.view._mesh_lines.visible()
    w.edges_check.setChecked(False)
    assert not w.view._mesh_lines.visible()
    # coloured, labelled axes in the corner: X red, Y green, Z blue
    labels = {a[0]: a[1] for a in w.view.axes_screen()}
    assert labels == {"X": "#d62728", "Y": "#2ca02c", "Z": "#1f5fd6"}
    img = w.view.grabFramebuffer()
    r = img.devicePixelRatio()
    corner = [QtGui.QColor(img.pixel(int(x * r), int(y * r))) for x in range(10, 130, 3)
              for y in range(w.view.height() - 130, w.view.height() - 5, 3)]
    assert any(c.red() > 180 and c.green() < 90 for c in corner)              # some red axis pixels
    # arrow settings redraw the view
    n_before = len(w.view._overlays)
    w.labels_check.setChecked(False)
    assert len(w.view._overlays) < n_before
    w.style_combo.setCurrentIndex(w.style_combo.findData(NODAL))
    assert not w.count_spin.isEnabled()
    w.size_slider.setValue(20)
    assert "20%" in w.size_label.text()
    # the Close button has the green tick and closes the window
    assert not w.close_button.icon().isNull()
    w.close_button.click()
    assert not w.isVisible()
