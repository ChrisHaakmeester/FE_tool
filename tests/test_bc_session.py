"""Click logic (no window): picking faces and points, applying conditions, reading/writing files.
Also the two assignment beams end to end: STL -> mesher -> .inp -> faces -> boundary conditions."""
from pathlib import Path

import numpy as np
import pytest

from fe_tool.bc import load_mesh, save_mesh, save_bc_arrays, load_bc_arrays
from fe_tool.bc.session import PickerSession
from fe_tool.sample_meshes import l_bracket, beam

ROOT = Path(__file__).resolve().parents[1]


def face_of(session, face_id):
    """a 3D point inside the given face, to stand in for a mouse click"""
    f = next(f for f in session.faces if f.id == face_id)
    tri = session.mesh.boundary_triangles[f.tri_ids[0]]
    return session.mesh.nodes[tri].mean(axis=0)


def test_click_face_fixed_and_click_face_force():
    s = PickerSession(l_bracket())
    s.pick_point(face_of(s, 1))
    assert s.picked_face.id == 1 and "Face 1" in s.pick_text and "-x" in s.pick_text
    s.apply_fixed("xyz")
    s.pick_point(face_of(s, 3))
    s.apply_force((0, 0, -500))
    fixed_dofs, fixed_values, f = s.bcs.build()
    # face 1 is 20 x 10 mm in 5 mm cells: corner grid 5 x 3 -> with mid-nodes a 9 x 5 grid = 45 nodes
    assert len(fixed_dofs) == 3 * 45 and (fixed_values == 0).all()
    assert np.allclose(f.reshape(-1, 3).sum(axis=0), (0, 0, -500))           # TOTAL force is exactly 500 N
    assert s.warnings() == []


def test_click_resolves_to_the_clicked_face_everywhere():
    s = PickerSession(l_bracket())
    for f in s.faces:
        for tri_id in f.tri_ids:                                              # every triangle of every face
            tri = s.mesh.boundary_triangles[tri_id]
            assert s.pick_triangle(tri_id, s.mesh.nodes[tri].mean(axis=0)) and s.picked_face.id == f.id


def test_point_mode_picks_nearest_node_including_midside():
    m = l_bracket()
    s = PickerSession(m)
    s.set_mode("point")
    s.pick_point((59.9, 0.1, 10.0))                                           # near the corner (60, 0, 10)
    assert np.allclose(m.nodes[s.picked_node], (60, 0, 10))
    s.pick_point((60.0, 2.4, 10.0))                                           # near the mid-node (60, 2.5, 10)
    assert np.allclose(m.nodes[s.picked_node], (60, 2.5, 10))
    s.apply_force((0, 0, -50))
    f = s.bcs.build().f.reshape(-1, 3)
    assert np.allclose(f[s.picked_node], (0, 0, -50)) and np.allclose(f.sum(axis=0), (0, 0, -50))
    with pytest.raises(ValueError, match="Pressure needs a face"):
        s.apply_pressure(1.0)


def test_ray_pick_hits_the_nearest_face():
    s = PickerSession(beam())                                                 # 60 x 10 x 10 box
    # looking down from above at x = 30: the first thing hit is the top face (z = 10), not the bottom
    s.pick_ray((30, 5, 100), (0, 0, -1))
    assert s.picked_face.direction == "+z"
    s.pick_ray((30, 5, -100), (0, 0, 1))
    assert s.picked_face.direction == "-z"
    s.pick_ray((-100, 5, 5), (1, 0, 0))                                       # from the left: the x = 0 end
    assert s.picked_face.direction == "-x"
    assert "Nothing there" in s.pick_ray((30, 50, 100), (0, 0, -1))           # misses the part
    assert s.picked_face is None


def test_ray_pick_point_mode():
    s = PickerSession(beam())
    s.set_mode("point")
    s.pick_ray((59.9, 0.1, 100), (0, 0, -1))                                  # straight down, next to corner (60, 0, 10)
    assert np.allclose(s.mesh.nodes[s.picked_node], (60, 0, 10))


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
    with pytest.raises(ValueError, match="not on the surface"):
        s.pick_point((30, 5, 5))                                              # inside the part, not on its skin


# ---------- reading a mesh in, writing arrays out ----------
def test_mesh_file_round_trip(tmp_path):
    m = l_bracket()
    save_mesh(m, tmp_path / "m.npz")
    m2 = load_mesh(tmp_path / "m.npz")
    assert np.array_equal(m.nodes, m2.nodes) and np.array_equal(m.elements, m2.elements)


def test_load_mesh_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "nope.npz")
    np.savez(tmp_path / "bad.npz", points=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="'nodes' and 'elements'"):
        load_mesh(tmp_path / "bad.npz")
    (tmp_path / "m.vtu").write_text("x")
    with pytest.raises(ValueError, match="use an .inp"):
        load_mesh(tmp_path / "m.vtu")


def test_bc_arrays_round_trip(tmp_path):
    s = PickerSession(beam())
    s.pick_point(face_of(s, 1)); s.apply_fixed("xyz")
    s.pick_point(face_of(s, 2)); s.apply_force((0, -10, 0))
    built = s.bcs.build()
    save_bc_arrays(built, tmp_path / "bc.npz")
    back = load_bc_arrays(tmp_path / "bc.npz")
    assert np.array_equal(back.fixed_dofs, built.fixed_dofs) and np.allclose(back.f, built.f)


# ---------- the assignment beams, end to end ----------
@pytest.fixture(scope="module")
def beam_meshes(tmp_path_factory):
    pytest.importorskip("gmsh")
    from fe_tool.mesher.stl_to_inp import run
    out = tmp_path_factory.mktemp("beams")
    meshes = {}
    for name in ("Simple_Beam", "Modified_Beam"):
        _, inp = run(str(ROOT / "examples" / "stl" / f"{name}.STL"), 100, "mm", "mm",
                     str(out / f"{name}.inp"), log=lambda *a: None)
        meshes[name] = load_mesh(inp)
    return meshes


# Modified_Beam: a plate 1000 mm wide at the root, tapering to the tip, with 4 holes. Its sloped side
# runs through a rounded corner (fillet) into the flat tip end (x = 10000, y 0..174.7, z 0..150).
# With no crease there, the tip end belongs to the same face as the fillet and the sloped side.
MODIFIED_TIP_AREA = 174.7 * 150          # from the STL


@pytest.mark.parametrize("name, n_faces, n_curved", [("Simple_Beam", 6, 0), ("Modified_Beam", 9, 5)])
def test_beam_faces_come_from_the_mesher(beam_meshes, name, n_faces, n_curved):
    s = PickerSession(beam_meshes[name])
    assert len(s.faces) == n_faces
    assert sum(f.direction == "curved" for f in s.faces) == n_curved   # Modified: 4 holes + sloped side
    assert all(f.name == f"SURF_{f.id}" for f in s.faces)             # numbers match the .inp


def pick_tip(s, name):
    """Select the flat tip end at x = 10000."""
    if name == "Simple_Beam":
        s.pick_point(face_of(s, next(f for f in s.faces if f.direction == "+x").id))
    else:
        s.set_mode("flat")
        s.pick_point((10000, 80, 75))
    return s.picked_face


def test_flat_area_pick_finds_just_the_tip_of_the_tapered_beam(beam_meshes):
    mesh = beam_meshes["Modified_Beam"]
    s = PickerSession(mesh)
    s.pick_point((10000, 80, 75))                                     # Face mode: the whole merged face
    whole = s.picked_face
    assert whole.direction == "curved" and whole.area > 1e6
    tip = pick_tip(s, "Modified_Beam")                                # Flat area mode: just the end
    assert tip.direction == "+x" and tip.title == f"flat area of face {whole.id}"
    assert np.allclose(mesh.nodes[tip.node_ids, 0], 10000)
    # triangles that cross into the fillet are left out, so the area can be a little under the STL's
    assert 0.85 * MODIFIED_TIP_AREA < tip.area <= MODIFIED_TIP_AREA * 1.001
    assert "Flat area of face" in s.pick_text


@pytest.mark.parametrize("name", ["Simple_Beam", "Modified_Beam"])
def test_beam_cantilever_setup(beam_meshes, name):
    """Clamp the x = 0 end, push the x = 10000 end down with 1000 N: what the assignment needs."""
    mesh = beam_meshes[name]
    s = PickerSession(mesh)
    clamp = next(f for f in s.faces if f.direction == "-x")
    assert np.allclose(mesh.nodes[clamp.node_ids, 0], 0)
    s.pick_point(face_of(s, clamp.id)); s.apply_fixed("xyz")
    tip = pick_tip(s, name)
    assert np.allclose(mesh.nodes[tip.node_ids, 0], 10000)
    s.apply_force((0, 0, -1000))
    dofs, values, f = s.bcs.build()
    F = f.reshape(-1, 3)
    assert np.allclose(F.sum(axis=0), (0, 0, -1000))
    assert len(dofs) == 3 * len(clamp.node_ids)                       # every clamp node, mid-nodes too
    loaded = np.flatnonzero(np.abs(F[:, 2]) > 0)
    assert np.allclose(mesh.nodes[loaded, 0], 10000)
    assert not np.isin(loaded, np.unique(mesh.elements[:, :4])).any() # face loads only on mid-side nodes
    assert s.warnings() == []


def test_hole_can_be_picked_as_one_face_and_loaded(beam_meshes):
    # a pin load in a hole: pick any triangle of the hole and the whole hole is selected
    mesh = beam_meshes["Modified_Beam"]
    s = PickerSession(mesh)
    holes = [f for f in s.faces if f.direction == "curved" and f.area < 3e5]
    assert len(holes) == 4
    hole = holes[0]
    s.pick_triangle(int(hole.tri_ids[len(hole.tri_ids) // 2]), hole.center)
    assert s.picked_face.id == hole.id
    s.apply_force((0, 0, -250))
    assert np.allclose(s.bcs.build().f.reshape(-1, 3).sum(axis=0), (0, 0, -250))
