"""Tests for the boundary-condition module on 10-node tetrahedra (no window needed).

Expected numbers are worked out by hand in the comments. Key facts for a Tet10 box mesh:
  * a cube cell split into 6 tets has 8 corners + 12 edge mid-nodes + 6 face-diagonal mid-nodes
    + 1 body-diagonal mid-node = 27 nodes
  * on a 6-node triangle, a uniform load gives the corners 0 and each mid-side node 1/3 of the triangle's load
"""
import numpy as np
import pytest

from fe_tool.bc import (BoundaryConditions, select_plane, select_box, select_sphere, select_nearest,
                        select_nodes, find_faces, get_face, select_face)
from fe_tool.bc.loads import traction_to_nodal
from fe_tool.mesh import TetMesh
from fe_tool.sample_meshes import make_box_mesh, l_bracket, beam

CUBE = make_box_mesh((10, 10, 10), (1, 1, 1))


def node_at(mesh, xyz):
    d = np.linalg.norm(mesh.nodes - np.asarray(xyz, float), axis=1)
    assert d.min() < 1e-9, f"no node at {xyz}"
    return int(np.argmin(d))


# ---------- mesh ----------
def test_cube_has_27_nodes_and_12_outward_surface_triangles():
    assert CUBE.n_nodes == 27
    tri = CUBE.boundary_tri6
    assert tri.shape == (12, 6)                               # 6 faces x 2 triangles
    a, b, c = (CUBE.nodes[tri[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    assert (np.einsum("ij,ij->i", normal, (a + b + c) / 3 - 5.0) > 0).all()   # every normal points out
    assert np.isclose(0.5 * np.linalg.norm(normal, axis=1).sum(), 600.0)    # surface area 6 * 100


def test_box_mesh_volume_and_midside_nodes():
    m = make_box_mesh((4, 3, 2), (4, 3, 2))
    assert np.isclose(m.volumes().sum(), 24.0)
    X, E = m.nodes, m.elements
    for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]):
        assert np.allclose(X[E[:, 4 + k]], 0.5 * (X[E[:, a]] + X[E[:, b]]))


# ---------- selection ----------
def test_select_plane_includes_midside_nodes():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    # x = 0 face: a 3x3 grid of corners plus every mid-node on that face -> the full 5x5 grid at 2.5 mm spacing
    sel = select_plane(m, "x", 0.0)
    assert len(sel) == 25
    assert np.allclose(np.sort(np.unique(m.nodes[sel.node_ids, 1])), [0, 2.5, 5, 7.5, 10])
    assert len(select_plane(m, "x", 5.0)) == 25               # a cutting plane through the middle


def test_select_box_sphere_nearest():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    assert len(select_box(m, (0, 0, 0), (5, 5, 5))) == 27     # one cell: 27 nodes, like the cube
    assert len(select_sphere(m, (0, 0, 0), 2.6)) == 4         # origin + 3 edge mid-nodes at 2.5 mm
    sel = select_nearest(m, (9.9, 0.2, 0.1))
    assert len(sel) == 1 and np.allclose(m.nodes[sel.node_ids[0]], (10, 0, 0))


def test_empty_selection_gives_helpful_error():
    with pytest.raises(ValueError, match="mesh spans"):
        select_plane(CUBE, "x", 99.0)
    with pytest.raises(ValueError):
        select_nodes(CUBE, [999])


# ---------- the cube example ----------
def cube_bcs():
    bcs = BoundaryConditions(CUBE)
    bcs.fix(select_plane(CUBE, "x", 0.0))
    bcs.face_force(select_plane(CUBE, "x", 10.0), (1000, 0, 0))
    return bcs


def test_cube_fixed_face_fixes_all_9_nodes():
    dofs, values, _ = cube_bcs().build()
    assert len(dofs) == 27 and (values == 0).all()            # 9 nodes on x = 0 (4 corners, 5 mid-nodes) x 3
    fixed_nodes = np.unique(dofs // 3)
    assert np.allclose(CUBE.nodes[fixed_nodes, 0], 0)


def test_cube_face_force_goes_to_midside_nodes():
    # x = 10 face: 2 triangles of 50 mm^2, each carries 500 N -> 500/3 N on each of its 3 mid-nodes.
    # The diagonal mid-node is in both triangles: 1000/3. The 4 edge mid-nodes: 500/3. Corners: 0.
    F = cube_bcs().build().f.reshape(-1, 3)
    assert np.allclose(F.sum(axis=0), (1000, 0, 0))
    face = select_plane(CUBE, "x", 10.0).node_ids
    corners = [node_at(CUBE, (10, y, z)) for y in (0, 10) for z in (0, 10)]
    edge_mids = [node_at(CUBE, p) for p in [(10, 5, 0), (10, 5, 10), (10, 0, 5), (10, 10, 5)]]
    diagonal = node_at(CUBE, (10, 5, 5))
    assert np.allclose(F[corners], 0)
    assert np.allclose(F[edge_mids, 0], 500 / 3)
    assert np.isclose(F[diagonal, 0], 1000 / 3)
    others = np.setdiff1d(np.arange(CUBE.n_nodes), face)
    assert np.allclose(F[others], 0)


def test_consistent_load_on_one_triangle():
    nodes = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = traction_to_nodal(6, nodes, np.array([[0, 1, 2, 3, 4, 5]]), (0, 0, -3.0)).reshape(-1, 3)
    # area 2 mm^2 x 3 MPa = 6 N: corners 0, each mid-node 2 N
    assert np.allclose(f[:3], 0) and np.allclose(f[3:, 2], -2.0)


def test_surface_load_refuses_3_node_triangles():
    with pytest.raises(ValueError, match="6-node"):
        traction_to_nodal(3, np.eye(3), np.array([[0, 1, 2]]), (0, 0, 1))


# ---------- loads ----------
def test_distribution_is_area_weighted_on_uneven_mesh():
    m = make_box_mesh((10, 10, 10), (3, 2, 1))
    bcs = BoundaryConditions(m)
    bcs.face_force(select_plane(m, "x", 10.0), (0, 600, -300))
    F = bcs.build().f.reshape(-1, 3)
    assert np.allclose(F.sum(axis=0), (0, 600, -300))


def test_pressure_resultant_points_into_part():
    m = make_box_mesh((10, 10, 10), (2, 2, 2))
    bcs = BoundaryConditions(m)
    bcs.pressure(select_plane(m, "x", 10.0), 2.0)             # 2 MPa on 100 mm^2 = 200 N, pushing -x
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
    bcs = BoundaryConditions(CUBE)
    bcs.fix(select_plane(CUBE, "x", 0.0), dirs="x")
    bcs.constrain(select_plane(CUBE, "x", 10.0), x=0.5)
    dofs, values, _ = bcs.build()
    assert len(dofs) == 18 and set(dofs % 3) == {0}           # 9 nodes per face, x only
    assert sorted(set(values)) == [0.0, 0.5]


def test_conflicting_constraints_raise():
    bcs = BoundaryConditions(CUBE)
    bcs.fix(select_plane(CUBE, "x", 0.0))
    bcs.constrain(select_plane(CUBE, "y", 0.0), x=1.0)        # shares the x = 0, y = 0 edge
    with pytest.raises(ValueError, match="conflicting"):
        bcs.build()


def test_remove_and_bad_input():
    bcs = BoundaryConditions(CUBE)
    item = bcs.fix(select_plane(CUBE, "x", 0.0))
    bcs.remove(item.id)
    assert bcs.build().fixed_dofs.size == 0
    with pytest.raises(KeyError):
        bcs.remove(item.id)
    with pytest.raises(ValueError):
        bcs.fix(select_plane(CUBE, "x", 0.0), dirs="q")
    with pytest.raises(ValueError):
        bcs.constrain(select_plane(CUBE, "x", 0.0))
    with pytest.raises(ValueError):
        bcs.point_force(select_nearest(CUBE, (0, 0, 0)), (np.nan, 0, 0))


# ---------- checks ----------
def test_check_flags_problems():
    assert any("No constraints" in w for w in BoundaryConditions(CUBE).check())

    bcs = BoundaryConditions(CUBE)
    bcs.fix(select_plane(CUBE, "x", 0.0), dirs="x")           # only blocks x translation
    bcs.face_force(select_plane(CUBE, "x", 10.0), (100, 0, 0))
    assert any("Under-constrained" in w for w in bcs.check())

    assert cube_bcs().check() == []

    one_node = BoundaryConditions(CUBE)
    one_node.fix(select_nearest(CUBE, (0, 0, 0)))             # 3 dofs: can still rotate
    one_node.point_force(select_nearest(CUBE, (10, 10, 10)), (0, 0, -1))
    assert any("Under-constrained" in w for w in one_node.check())

    no_load = BoundaryConditions(CUBE)
    no_load.fix(select_plane(CUBE, "x", 0.0))
    assert any("No loads" in w for w in no_load.check())


def test_summary_mentions_items_and_total():
    text = cube_bcs().summary()
    assert "plane x=0" in text and "1000" in text and "27" in text


# ---------- drawing geometry (no window needed) ----------
def test_setup_geometry_for_each_item():
    from fe_tool.bc.viz import setup_geometry
    m = make_box_mesh((60, 10, 10), (6, 2, 2))
    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0))
    bcs.face_force(select_plane(m, "x", 60.0), (0, 0, -300.0))
    bcs.point_force(select_nearest(m, (30, 5, 0)), (100.0, 0, 0))
    pieces = {p["kind"]: p for p in setup_geometry(bcs)}
    assert pieces["constraint"]["arrows"] is None and len(pieces["constraint"]["points"]) == 25
    origins, vectors = pieces["face_force"]["arrows"]
    # only mid-side nodes carry face load: the 5x5 grid on the end face minus its 3x3 corners = 16
    assert len(origins) == len(vectors) == 16 and pieces["face_force"]["tri_ids"] is not None
    assert pieces["point_force"]["arrows"][1].shape == (1, 3)


# ---------- numbered faces ----------
def test_flat_faces_on_box_without_named_surfaces():
    faces = find_faces(make_box_mesh((10, 10, 10), (2, 2, 2)))
    assert [f.id for f in faces] == [1, 2, 3, 4, 5, 6]
    assert [f.direction for f in faces] == ["-x", "+x", "-y", "+y", "-z", "+z"]
    assert np.allclose([f.area for f in faces], 100.0)
    assert all(len(f.node_ids) == 25 for f in faces)


def test_l_bracket_faces():
    m = l_bracket()
    faces = find_faces(m)
    assert len(faces) == 8
    assert np.isclose(sum(f.area for f in faces), 2 * 900 + 160 * 10)       # 2 end caps + perimeter * thickness
    assert np.isclose(get_face(faces, 1).area, 200) and np.isclose(get_face(faces, 3).area, 100)
    assert np.allclose(get_face(faces, 3).center[0], 60)                    # face 3 is the free end at x = 60
    with pytest.raises(ValueError, match="no face 9"):
        select_face(faces, 9)


def test_face_selection_uses_exact_triangles_and_loads_sum():
    m = l_bracket()
    faces = find_faces(m)
    bcs = BoundaryConditions(m)
    bcs.face_force(select_face(faces, 3), (0, 0, -500))
    bcs.pressure(select_face(faces, 8), 0.2)                                # 0.2 MPa * 900 mm^2 = 180 N down
    assert np.allclose(bcs.build().f.reshape(-1, 3).sum(axis=0), (0, 0, -680))
    assert len(select_face(faces, 3).triangles(m)) == len(faces[2].triangles)


def test_named_surfaces_become_faces_with_their_numbers():
    # Two named surfaces on the cube: x = 0 as SURF_7 and x = 10 as SURF_2 (numbers kept, not renumbered)
    b = CUBE.boundary_faces
    tri = CUBE.boundary_triangles
    on = lambda x: b[np.all(np.isclose(CUBE.nodes[tri, 0], x), axis=1)]
    m = TetMesh(CUBE.nodes, CUBE.elements, surfaces={"SURF_7": on(0), "SURF_2": on(10), "EXTERIOR": b})
    faces = find_faces(m)
    assert [(f.id, f.name, f.direction) for f in faces] == [(2, "SURF_2", "+x"), (7, "SURF_7", "-x")]
    assert np.isclose(get_face(faces, 7).area, 100)


# --- display helpers (smooth load arrows, labels, arrow heads) ---------------------------------
def test_even_sample_spreads_points():
    from fe_tool.bc.viz import even_sample
    g = np.stack(np.meshgrid(np.arange(100.0), np.arange(100.0), [0.0]), axis=-1).reshape(-1, 3)
    k = even_sample(g, area=100.0 * 100.0, n=25)
    assert 15 <= len(k) <= 40 and len(set(k.tolist())) == len(k)
    picked = g[k]
    gaps = np.linalg.norm(picked[:, None] - picked[None], axis=2) + 1e9 * np.eye(len(k))
    assert gaps.min(axis=1).min() > 8.0                   # no two arrows bunched together
    assert len(even_sample(g[:10], 1e4, 25)) == 10        # fewer points than asked: keep them all


def test_smooth_arrows_are_even_and_sum_matches_direction():
    from fe_tool.bc.viz import setup_geometry, SMOOTH
    m = beam(60.0, 10.0, 10.0, cell=2.5)
    bcs = BoundaryConditions(m)
    bcs.fix(select_plane(m, "x", 0.0))
    bcs.face_force(select_plane(m, "x", 60.0), (0.0, 0.0, -100.0))
    bcs.pressure(select_plane(m, "z", 10.0), 1.0)
    pieces = {p["kind"]: p for p in setup_geometry(bcs, 0.1, style=SMOOTH, arrows_per_load=10)}
    tips, vec = pieces["face_force"]["arrows"]
    assert 4 <= len(tips) <= 16
    assert np.allclose(np.linalg.norm(vec, axis=1), np.linalg.norm(vec[0]))      # uniform load, equal arrows
    assert np.allclose(vec / np.linalg.norm(vec, axis=1)[:, None], [0, 0, -1])
    tips_p, vec_p = pieces["pressure"]["arrows"]
    assert np.allclose(vec_p[:, 2] / np.linalg.norm(vec_p, axis=1), -1)          # pushes into the top face
    assert np.all(tips_p[:, 2] >= 10.0)                                          # ends on (just above) it
    assert pieces["face_force"]["text"].startswith("F = 100 N")
    assert pieces["pressure"]["text"] == "p = 1 MPa"
    assert pieces["constraint"]["text"] == "Fixed x, y, z"
    assert len(pieces["constraint"]["points"]) < len(select_plane(m, "x", 0.0))  # markers thinned


def test_arrow_heads_point_at_tips():
    from fe_tool.bc.viz import arrow_heads
    tips = np.array([[0.0, 0, 0], [5.0, 5, 5]])
    dirs = np.array([[0.0, 0, 1], [1.0, 0, 0]])
    verts, faces = arrow_heads(tips, dirs, np.array([2.0, 1.0]), np.array([0.5, 0.25]), segments=8)
    assert verts.shape == (2 * 10, 3) and faces.shape == (2 * 16, 3)
    assert np.allclose(verts[0], tips[0]) and np.allclose(verts[1], [0, 0, -2])     # point and base centre
    assert np.allclose(verts[10], tips[1]) and np.allclose(verts[11], [4, 5, 5])
