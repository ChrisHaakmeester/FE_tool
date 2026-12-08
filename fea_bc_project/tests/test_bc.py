import numpy as np
import pytest
from fea_bc import (Mesh, BoundaryConditions, select_plane, select_box,
                    select_sphere, select_nearest, select_nodes)
from sample_meshes import make_box_mesh, l_bracket, beam

# the exact cube from the earlier example (node numbering differs from make_box_mesh)
CUBE = Mesh(
    nodes=[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]],
    elements=[[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]],
)


# ---------- mesh ----------
def test_boundary_triangles_of_cube():
    tris = CUBE.boundary_triangles
    assert len(tris) == 12                                    # 6 faces x 2 triangles
    a, b, c = (CUBE.nodes[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    outward = np.einsum("ij,ij->i", normal, (a + b + c) / 3 - CUBE.nodes.mean(axis=0))
    assert (outward > 0).all()                                # every normal points out
    assert np.isclose(0.5 * np.linalg.norm(normal, axis=1).sum(), 600.0)   # surface area 6*100


def test_box_mesh_surface_area_and_volume():
    m = make_box_mesh((4, 3, 2), (4, 3, 2))
    p = m.nodes[m.elements]
    vol = np.abs(np.linalg.det(p[:, 1:] - p[:, :1])).sum() / 6
    assert np.isclose(vol, 24.0)
    a, b, c = (m.nodes[m.boundary_triangles[:, i]] for i in range(3))
    assert np.isclose(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum(), 2 * (12 + 8 + 6))


# ---------- selection ----------
def test_select_plane_box_sphere_nearest():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    assert len(select_plane(m, "x", 0.0)) == 9
    assert len(select_plane(m, "x", 5.0)) == 9                # a cutting plane through the middle
    assert len(select_plane(m, (1, 1, 0), 10.0 / 2 ** 0.5)) == 9   # slanted plane x+y=10: (0,10),(5,5),(10,0) x 3 levels
    assert len(select_plane(m, (1, 1, 0), 0.0)) == 3          # x+y=0 touches only the origin edge
    assert len(select_box(m, (0, 0, 0), (5, 5, 5))) == 8
    assert len(select_sphere(m, (0, 0, 0), 5.1)) == 4         # origin + 3 neighbours at distance 5
    sel = select_nearest(m, (9.9, 0.2, 0.1))
    assert len(sel) == 1 and np.allclose(m.nodes[sel.node_ids[0]], (10, 0, 0))


def test_empty_selection_gives_helpful_error():
    m = make_box_mesh()
    with pytest.raises(ValueError, match="mesh spans"):
        select_plane(m, "x", 99.0)
    with pytest.raises(ValueError):
        select_nodes(m, [999])


# ---------- the cube example ----------
def cube_bcs():
    bcs = BoundaryConditions(CUBE)
    bcs.fix(select_plane(CUBE, "x", 0.0))
    bcs.face_force(select_plane(CUBE, "x", 10.0), (1000, 0, 0))
    return bcs


def test_cube_example_constraints():
    dofs, values, f = cube_bcs().build()
    assert dofs.tolist() == [0, 1, 2, 9, 10, 11, 12, 13, 14, 21, 22, 23]
    assert (values == 0).all()


def test_cube_example_total_and_area_weighting():
    _, _, f = cube_bcs().build()
    F = f.reshape(-1, 3)
    assert np.allclose(F.sum(axis=0), (1000, 0, 0))
    # x=10 face is split by the diagonal 1-6: those two nodes touch both triangles
    assert np.allclose(F[[1, 6], 0], 1000 / 3)
    assert np.allclose(F[[2, 5], 0], 1000 / 6)
    assert np.allclose(F[[0, 3, 4, 7]], 0)


# ---------- loads ----------
def test_distribution_is_area_weighted_on_uneven_mesh():
    m = make_box_mesh((10, 10, 10), (3, 2, 1))
    bcs = BoundaryConditions(m)
    bcs.face_force(select_plane(m, "x", 10.0), (0, 600, -300))
    F = bcs.build().f.reshape(-1, 3)
    assert np.allclose(F.sum(axis=0), (0, 600, -300))
    face = select_plane(m, "x", 10.0).node_ids
    assert len(np.unique(F[face, 1].round(9))) > 1            # corner/edge/interior nodes differ


def test_pressure_resultant_points_into_part():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    bcs = BoundaryConditions(m)
    bcs.pressure(select_plane(m, "x", 10.0), 2.0)             # 2 MPa on 100 mm^2
    assert np.allclose(bcs.build().f.reshape(-1, 3).sum(axis=0), (-200, 0, 0))
    bcs2 = BoundaryConditions(m)
    bcs2.pressure(select_plane(m, "x", 0.0), 2.0)             # on the opposite face -> pushes +x
    assert np.allclose(bcs2.build().f.reshape(-1, 3).sum(axis=0), (200, 0, 0))


def test_traction_equals_face_force_for_same_resultant():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    a, b = BoundaryConditions(m), BoundaryConditions(m)
    sel = select_plane(m, "z", 10.0)
    a.traction(sel, (0, 0, -5.0))                             # 5 MPa * 100 mm^2 = 500 N
    b.face_force(sel, (0, 0, -500.0))
    assert np.allclose(a.build().f, b.build().f)


def test_point_force_rules():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    bcs = BoundaryConditions(m)
    node = select_nearest(m, (10, 10, 10))
    bcs.point_force(node, (0, 0, -50))
    f = bcs.build().f
    assert np.allclose(f[3 * node.node_ids[0]: 3 * node.node_ids[0] + 3], (0, 0, -50))
    face = select_plane(m, "z", 10.0)
    with pytest.raises(ValueError, match="split"):
        bcs.point_force(face, (0, 0, -90))
    bcs.clear()
    bcs.point_force(face, (0, 0, -90), split=True)
    assert np.allclose(bcs.build().f.reshape(-1, 3).sum(axis=0), (0, 0, -90))


def test_surface_load_on_interior_nodes_is_rejected():
    m = make_box_mesh((10, 10, 10), (4, 4, 4))
    interior = select_plane(m, "x", 5.0)                      # cuts through the middle, not a surface
    with pytest.raises(ValueError, match="no surface faces"):
        BoundaryConditions(m).face_force(interior, (1, 0, 0))


# ---------- constraints ----------
def test_prescribed_displacement_and_roller():
    m = make_box_mesh((10, 10, 10), (1, 1, 1))
    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0), dirs="x")
    bcs.constrain(select_plane(m, "x", 10.0), x=0.5)
    dofs, values, _ = bcs.build()
    assert len(dofs) == 8 and set(dofs % 3) == {0}
    assert sorted(set(values)) == [0.0, 0.5]


def test_conflicting_constraints_raise():
    m = make_box_mesh()
    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0))
    bcs.constrain(select_plane(m, "y", 0.0), x=1.0)           # shares nodes with x=0 plane
    with pytest.raises(ValueError, match="conflicting"):
        bcs.build()


def test_remove_and_bad_input():
    m = make_box_mesh()
    bcs = BoundaryConditions(m)
    item = bcs.fix(select_plane(m, "x", 0.0))
    bcs.remove(item.id)
    assert bcs.build().fixed_dofs.size == 0
    with pytest.raises(KeyError):
        bcs.remove(item.id)
    with pytest.raises(ValueError):
        bcs.fix(select_plane(m, "x", 0.0), dirs="q")
    with pytest.raises(ValueError):
        bcs.constrain(select_plane(m, "x", 0.0))
    with pytest.raises(ValueError):
        bcs.point_force(select_nearest(m, (0, 0, 0)), (np.nan, 0, 0))


# ---------- checks ----------
def test_check_flags_problems():
    m = make_box_mesh()
    assert any("No constraints" in w for w in BoundaryConditions(m).check())

    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0), dirs="x")              # only blocks x translation
    bcs.face_force(select_plane(m, "x", 10.0), (100, 0, 0))
    assert any("Under-constrained" in w for w in bcs.check())

    good = cube_bcs()
    assert good.check() == []

    one_node = BoundaryConditions(m)
    one_node.fix(select_nearest(m, (0, 0, 0)))                # 3 dofs: can still rotate
    one_node.point_force(select_nearest(m, (10, 10, 10)), (0, 0, -1))
    assert any("Under-constrained" in w for w in one_node.check())

    no_load = BoundaryConditions(m)
    no_load.fix(select_plane(m, "x", 0.0))
    assert any("No loads" in w for w in no_load.check())


def test_summary_mentions_items_and_total():
    text = cube_bcs().summary()
    assert "plane x=0" in text and "1000" in text and "12" in text


# ---------- 3D view geometry (no window needed) ----------
def test_viz_geometry_for_each_item():
    pytest.importorskip("pyvista")
    from fea_bc.viz import setup_geometry
    m = make_box_mesh((60, 10, 10), (6, 2, 2))
    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0))
    bcs.face_force(select_plane(m, "x", 60.0), (0, 0, -300.0))
    bcs.point_force(select_nearest(m, (30, 5, 0)), (100.0, 0, 0))
    pieces = {p["kind"]: p for p in setup_geometry(bcs)}
    assert pieces["constraint"]["arrows"] is None and len(pieces["constraint"]["points"]) == 9
    origins, vectors = pieces["face_force"]["arrows"]
    assert len(origins) == len(vectors) == 9 and pieces["face_force"]["faces"] is not None
    assert pieces["point_force"]["arrows"][1].shape == (1, 3)


# ---------- numbered faces and example meshes ----------
def test_find_faces_on_box():
    from fea_bc import find_faces
    faces = find_faces(make_box_mesh((10, 10, 10), (2, 2, 2)))
    assert [f.id for f in faces] == [1, 2, 3, 4, 5, 6]
    assert np.allclose([f.area for f in faces], 100.0)
    assert np.allclose(faces[0].normal, (-1, 0, 0)) and np.allclose(faces[5].normal, (0, 0, 1))
    assert all(len(f.node_ids) == 9 for f in faces)


def test_l_bracket_faces():
    from fea_bc import find_faces, get_face, select_face
    m = l_bracket()
    faces = find_faces(m)
    assert len(faces) == 8
    assert np.isclose(sum(f.area for f in faces), 2 * 900 + 160 * 10)       # 2 end caps + perimeter*thickness
    assert np.isclose(get_face(faces, 1).area, 200) and np.isclose(get_face(faces, 3).area, 100)
    assert np.allclose(get_face(faces, 3).center[0], 60)                    # face 3 is the free end at x=60
    with pytest.raises(ValueError, match="numbered 1 to 8"):
        select_face(faces, 9)
    used = np.unique(m.elements)
    assert len(used) == m.n_nodes                                           # no orphan nodes left over


def test_face_selection_uses_exact_triangles_and_loads_sum():
    from fea_bc import find_faces, select_face
    m = l_bracket()
    faces = find_faces(m)
    bcs = BoundaryConditions(m)
    bcs.face_force(select_face(faces, 3), (0, 0, -500))
    bcs.pressure(select_face(faces, 8), 0.2)                                # 0.2 MPa * 900 mm^2 = 180 N down
    assert np.allclose(bcs.build().f.reshape(-1, 3).sum(axis=0), (0, 0, -680))
    sel = select_face(faces, 3)
    assert len(sel.triangles(m)) == len(faces[2].triangles)


def test_choose_bcs_example_script_builds_cleanly():
    import importlib.util, pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "choose_bcs.py"
    spec = importlib.util.spec_from_file_location("choose_bcs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bcs = mod.build()
    assert bcs.check() == []
    assert np.allclose(bcs.build().f.reshape(-1, 3).sum(axis=0), (0, 0, -680))
