"""STL import-unit helpers, the import dialog, and the results-view colour helpers."""
import os
from pathlib import Path

import numpy as np
import pytest

from fe_tool.mesher.stl_to_inp import stl_bounds, suggest_element_size, units_warning
from fe_tool.sample_meshes import make_box_mesh

DATA = Path(__file__).resolve().parent / "data" / "stl"
BEAM = Path(__file__).resolve().parents[1] / "examples" / "stl" / "Simple_Beam.STL"
GUI = os.environ.get("FEA_BC_GUI_TEST")


# --- import units ----------------------------------------------------------------------------
def test_stl_bounds_converts_units():
    lo, hi = stl_bounds(BEAM, "mm", "mm")
    assert np.allclose(hi - lo, [10000, 1000, 150])
    lo_in, hi_in = stl_bounds(BEAM, "in", "mm")
    assert np.allclose(hi_in - lo_in, 25.4 * np.array([10000, 1000, 150]))


def test_suggested_element_size():
    assert suggest_element_size([10000, 1000, 150]) == 100.0           # the assignment beams
    assert suggest_element_size([100, 30, 30]) == 2.0                  # the test bracket
    assert suggest_element_size([1000, 1000, 1]) == 1.0                # never thicker than the part


@pytest.mark.parametrize("dims, unit, bad", [
    ([10000, 1000, 150], "mm", False),
    ([10000, 1000, 150], "in", True),                 # 254 m: mm file read as inches
    ([0.1, 0.03, 0.03], "mm", True),                  # 0.1 mm: metre file read as mm
    ([0.1, 0.03, 0.03], "m", False),
])
def test_units_warning(dims, unit, bad):
    assert (units_warning(dims, unit) is not None) == bad


# --- results colours -------------------------------------------------------------------------
def test_colormap_ends_are_blue_and_red():
    from fe_tool.gui.results_view import colormap
    assert np.allclose(colormap(0.0), [0, 0, 1])
    assert np.allclose(colormap(1.0), [1, 0, 0])
    assert np.allclose(colormap(-5), colormap(0)) and np.allclose(colormap(7), colormap(1))
    assert colormap(np.linspace(0, 1, 50)).shape == (50, 3)


def test_display_triangles_split_each_face_in_four():
    from fe_tool.gui.results_view import display_triangles
    m = make_box_mesh((10.0, 10.0, 10.0), (2, 2, 2))
    tri = display_triangles(m)
    assert tri.shape == (4 * len(m.boundary_tri6), 3)
    # the 4 pieces cover the same area as the 6-node triangle
    def area(t):
        a, b, c = (m.nodes[t[:, i]] for i in range(3))
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    assert np.isclose(area(tri), area(m.boundary_triangles))
    assert np.isclose(area(tri), 600.0)


def test_auto_scale_draws_max_displacement_at_ten_percent():
    from fe_tool.gui.results_view import auto_scale
    m = make_box_mesh((30.0, 40.0, 0.0001), (1, 1, 1))
    u = np.zeros((m.n_nodes, 3))
    assert auto_scale(m, u) == 0.0
    u[0] = [0, 0, 0.5]
    assert auto_scale(m, u) == pytest.approx(0.1 * 50.0 / 0.5, rel=0.01)


# --- windows (need a display; run with FEA_BC_GUI_TEST=1) ------------------------------------
@pytest.mark.skipif(not GUI, reason="set FEA_BC_GUI_TEST=1 to open windows")
def test_import_dialog_shows_size_in_chosen_unit():
    from fe_tool.bc.viz import qt_app
    from fe_tool.gui.import_dialog import ImportDialog
    app = qt_app()
    d = ImportDialog(stl_path=str(BEAM))
    d.set_unit("mm")
    assert "10000 x 1000 x 150 mm" in d.size_label.text()
    assert d.warning_label.text() == "" and d.mesh_button.isEnabled()
    assert d.values()["size"] == 100.0
    d.set_unit("in")
    assert "254000 x 25400 x 3810 mm" in d.size_label.text().replace("2.54e+05", "254000")
    assert "Check the STL unit" in d.warning_label.text()
    d.set_stl(str(DATA / "does_not_exist.stl"))
    assert not d.mesh_button.isEnabled()
    d.close()


@pytest.mark.skipif(not GUI, reason="set FEA_BC_GUI_TEST=1 to open windows")
def test_results_window_probe():
    from fe_tool.bc import BoundaryConditions, select_plane
    from fe_tool.bc.viz import qt_app
    from fe_tool.gui.results_view import ResultsWindow
    from fe_tool.materials import Material
    from fe_tool.solver import solve
    m = make_box_mesh((60.0, 10.0, 10.0), (6, 2, 2))
    b = BoundaryConditions(m)
    b.fix(select_plane(m, "x", 0.0))
    b.face_force(select_plane(m, "x", 60.0), (0, 0, -100.0))
    r = solve(m, Material("steel", E=200000, nu=0.3, yield_strength=250), b)
    app = qt_app()
    w = ResultsWindow(r)
    w.show()
    app.processEvents()
    tip = w.displayed_nodes()[np.argmin(np.linalg.norm(m.nodes - [60, 5, 10], axis=1))]
    text = w.probe_ray(tip + [0, 0, 100], [0, 0, -1])
    assert "von Mises" in text and w._probe_node is not None
    assert "Nothing there" in w.probe_ray([0, 0, 1000], [0, 0, 1])
    for i in range(w.quantity.count()):
        w.quantity.setCurrentIndex(i)                 # every result draws without error
    w.close()
