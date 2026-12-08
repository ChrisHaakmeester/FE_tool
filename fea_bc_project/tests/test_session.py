import numpy as np
import pytest
from fea_bc import load_mesh, save_mesh, save_bc_arrays, load_bc_arrays, Mesh
from fea_bc.session import PickerSession
from sample_meshes import l_bracket, beam


def face_of(session, face_id):
    """a 3D point inside the given face, to stand in for a mouse click"""
    f = next(f for f in session.faces if f.id == face_id)
    tri = session.mesh.boundary_triangles[f.tri_ids[0]]
    return session.mesh.nodes[tri].mean(axis=0)


def test_click_face_fixed_and_click_face_force():
    s = PickerSession(l_bracket())
    s.pick_point(face_of(s, 1))
    assert s.picked_face.id == 1 and "Face 1" in s.pick_text
    s.apply_fixed("xyz")
    s.pick_point(face_of(s, 3))
    s.apply_force((0, 0, -500))
    fixed_dofs, fixed_values, f = s.bcs.build()
    assert len(fixed_dofs) == 3 * 15 and (fixed_values == 0).all()           # 15 nodes on face 1
    assert np.allclose(f.reshape(-1, 3).sum(axis=0), (0, 0, -500))           # TOTAL force is exactly 500 N
    assert s.warnings() == []


def test_click_resolves_to_the_clicked_face_everywhere():
    s = PickerSession(l_bracket())
    for f in s.faces:
        for tri_id in f.tri_ids:                                              # every triangle of every face
            tri = s.mesh.boundary_triangles[tri_id]
            assert s.pick_triangle(tri_id, s.mesh.nodes[tri].mean(axis=0)) and s.picked_face.id == f.id


def test_point_mode_picks_nearest_corner_node():
    m = l_bracket()
    s = PickerSession(m)
    s.set_mode("point")
    s.pick_point((59.9, 0.1, 10.0))                                           # near the corner (60, 0, 10)
    assert np.allclose(m.nodes[s.picked_node], (60, 0, 10))
    s.apply_force((0, 0, -50))
    f = s.bcs.build().f.reshape(-1, 3)
    assert np.allclose(f[s.picked_node], (0, 0, -50)) and np.allclose(f.sum(axis=0), (0, 0, -50))
    with pytest.raises(ValueError, match="Pressure needs a face"):
        s.apply_pressure(1.0)


def test_apply_without_a_pick_is_a_friendly_error():
    s = PickerSession(l_bracket())
    with pytest.raises(ValueError, match="Click a face"):
        s.apply_fixed("xyz")
    assert s.bcs.items == []


def test_displacement_pressure_and_labels():
    s = PickerSession(l_bracket())
    s.pick_point(face_of(s, 3))
    item = s.apply_displacement(x=0.5)
    assert "Displacement x=0.5 mm: face 3" in item.label
    s.pick_point(face_of(s, 8))
    s.apply_pressure(0.2)
    s.pick_point(face_of(s, 1))
    s.apply_fixed("yz")
    dofs, values, f = s.bcs.build()
    assert 0.5 in values and set(dofs[values == 0.5] % 3) == {0}
    assert np.allclose(f.reshape(-1, 3).sum(axis=0), (0, 0, -180))            # 0.2 MPa * 900 mm^2 into the top


def test_conflicting_click_is_rejected_and_rolled_back():
    s = PickerSession(l_bracket())
    s.pick_point(face_of(s, 1))
    s.apply_displacement(x=1.0)
    n_before = len(s.bcs.items)
    s.pick_point(face_of(s, 1))
    with pytest.raises(ValueError, match="conflicting"):
        s.apply_fixed("x")                                                    # x already forced to 1.0 mm
    assert len(s.bcs.items) == n_before                                       # nothing half-applied


def test_remove_clear_and_status():
    s = PickerSession(beam())
    s.pick_point(face_of(s, 1)); a = s.apply_fixed("xyz")
    s.pick_point(face_of(s, 2)); s.apply_force((100, 0, 0))
    assert "2 conditions" in s.totals_text() and "(100, 0, 0)" in s.totals_text()
    s.remove(a.id)
    assert any("No constraints" in w for w in s.warnings())
    s.clear()
    assert s.bcs.items == []


def test_pick_point_off_the_surface_raises():
    s = PickerSession(beam())
    with pytest.raises(ValueError, match="not on the surface"):
        s.pick_point((500, 500, 500))


# ---------- reading a mesh in, writing arrays out ----------
def test_mesh_file_round_trip(tmp_path):
    m = l_bracket()
    save_mesh(m, tmp_path / "m.npz")
    m2 = load_mesh(tmp_path / "m.npz")
    assert np.array_equal(m.nodes, m2.nodes) and np.array_equal(m.elements, m2.elements)


def test_load_mesh_from_vtu(tmp_path):
    pv = pytest.importorskip("pyvista")
    m = beam()
    cells = np.hstack([np.full((len(m.elements), 1), 4), m.elements]).ravel()
    pv.UnstructuredGrid(cells, np.full(len(m.elements), pv.CellType.TETRA), m.nodes).save(str(tmp_path / "m.vtu"))
    m2 = load_mesh(tmp_path / "m.vtu")
    assert np.allclose(m.nodes, m2.nodes) and np.array_equal(m.elements, m2.elements)


def test_load_mesh_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "nope.npz")
    np.savez(tmp_path / "bad.npz", points=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="'nodes' and 'elements'"):
        load_mesh(tmp_path / "bad.npz")


def test_bc_arrays_round_trip(tmp_path):
    s = PickerSession(beam())
    s.pick_point(face_of(s, 1)); s.apply_fixed("xyz")
    s.pick_point(face_of(s, 2)); s.apply_force((0, -10, 0))
    built = s.bcs.build()
    save_bc_arrays(built, tmp_path / "bc.npz")
    back = load_bc_arrays(tmp_path / "bc.npz")
    assert np.array_equal(back.fixed_dofs, built.fixed_dofs) and np.allclose(back.f, built.f)
