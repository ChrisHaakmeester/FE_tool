"""Tests for the mesher (STL -> Tet10 -> .inp), the .inp reader, the mesh checker and TetMesh.

The test STLs are made by tests/data/make_test_stls.py at the start of the run
(they are not stored in git). Meshing needs gmsh:  pip install gmsh
"""
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from fe_tool.mesh import TetMesh, FACE_TRI6
from fe_tool.mesher.check import check_mesh
from fe_tool.mesher.inp import read_inp, InpError
from fe_tool.mesher.stl_to_inp import StlError, check_stl, read_stl, run

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def stl_dir(tmp_path_factory):
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_test_stls", DATA / "make_test_stls.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("stl")
    module.main(out)
    shutil.copy(DATA / "stl" / "bracket_mm.stl", out)
    for f in (ROOT / "examples" / "stl").glob("*.STL"):
        shutil.copy(f, out)
    return out


# name, element size, STL unit, expected number of faces, allowed volume change vs the STL
PARTS = [
    ("bracket_mm.stl", 5, "mm", 8, 1e-6),          # flat faces only: exact
    ("bracket_in.stl", 5, "in", 8, 1e-6),          # same part in inches, meshed in mm
    ("Simple_Beam.STL", 200, "mm", 6, 1e-6),
    ("Modified_Beam.STL", 100, "mm", 9, 0.005),    # beam with 4 round cut-outs
    ("plate_hole_mm.stl", 3, "mm", 7, 0.005),      # 6 sides + the hole as ONE face
    ("rod_mm.stl", 4, "mm", 3, 0.02),              # 2 ends + the round side as ONE face
    ("tube_thin_mm.stl", 4, "mm", 4, 0.01),        # 2 ends, inside, outside
    ("wing_naca0012_mm.stl", 6, "mm", 3, 0.01),    # 2 tips + the skin (sharp trailing edge)
    ("sphere_mm.stl", 5, "mm", 1, 0.02),           # no creases at all: one face
]


@pytest.fixture(scope="session")
def meshed(stl_dir, tmp_path_factory):
    """Mesh every part once: {name: (mesh_data from run(), TetMesh read back from the .inp)}."""
    out = tmp_path_factory.mktemp("inp")
    results = {}
    for name, size, unit, *_ in PARTS:
        data, inp = run(str(stl_dir / name), size, unit, "mm", str(out / (name + ".inp")), log=lambda *a: None)
        results[name] = (data, read_inp(inp))
    return results


# --- meshing every part ------------------------------------------------------------

@pytest.mark.parametrize("name, size, unit, n_faces, vol_tol", PARTS, ids=[p[0] for p in PARTS])
def test_part_meshes_cleanly(meshed, name, size, unit, n_faces, vol_tol):
    data, mesh = meshed[name]
    assert check_mesh(mesh) == []
    assert len([s for s in mesh.surfaces if s != "EXTERIOR"]) == n_faces
    assert mesh.volumes().sum() == pytest.approx(data["stl_volume"], rel=vol_tol)
    assert mesh.units == "mm"


@pytest.mark.parametrize("name", ["bracket_mm.stl", "plate_hole_mm.stl", "tube_thin_mm.stl", "rod_mm.stl"])
def test_no_sliver_elements(meshed, name):
    # the Netgen optimizer should leave no very flat elements on these parts
    assert meshed[name][0]["quality"].min() > 0.1


def test_inches_are_converted_to_mm(meshed):
    _, mm = meshed["bracket_mm.stl"]
    _, inch = meshed["bracket_in.stl"]
    assert inch.volumes().sum() == pytest.approx(27500, rel=1e-6)
    assert np.allclose(inch.nodes.max(axis=0), mm.nodes.max(axis=0))


def test_bracket_faces_have_the_right_areas_and_directions(meshed):
    _, mesh = meshed["bracket_mm.stl"]
    found = sorted((round(i["area"]), tuple(np.round(i["normal"]).astype(int)))
                   for s in mesh.surfaces if s != "EXTERIOR" for i in [mesh.surface_info(s)])
    expected = sorted([(275, (-1, 0, 0)), (275, (1, 0, 0)), (3000, (0, 0, -1)), (3000, (0, -1, 0)),
                       (500, (0, 1, 0)), (500, (0, 0, 1)), (2500, (0, 0, 1)), (2500, (0, 1, 0))])
    assert found == expected


def test_hole_is_one_face_with_the_right_area(meshed):
    # plate 100 x 50 x 5 with a 20 mm hole: the hole wall is pi * 20 * 5 = 314 mm^2
    # (A full hole's average normal is about zero, so find it by position: every node about 10 mm from
    # the axis. Mid-side nodes sit on straight chords, slightly inside the circle.)
    _, mesh = meshed["plate_hole_mm.stl"]

    def on_hole(name):
        xy = mesh.nodes[np.unique(mesh.surface_tri6(name)), :2]
        return np.allclose(np.linalg.norm(xy - (50, 25), axis=1), 10, atol=0.5)

    hole = [s for s in mesh.surfaces if s != "EXTERIOR" and on_hole(s)]
    assert len(hole) == 1
    assert mesh.surface_info(hole[0])["area"] == pytest.approx(math.pi * 20 * 5, rel=0.02)


# --- broken STLs -------------------------------------------------------------------------

def test_open_stl_is_refused_with_a_clear_message(stl_dir):
    with pytest.raises(StlError, match=r"not a closed surface.*4 open edge"):
        run(str(stl_dir / "open_box_mm.stl"), 2, "mm", "mm", log=lambda *a: None)


def test_garbage_file_is_refused(tmp_path):
    bad = tmp_path / "bad.stl"
    bad.write_bytes(bytes(range(256)) * 3)
    with pytest.raises(StlError, match="not a valid STL"):
        check_stl(str(bad))


def test_ascii_and_binary_stl_read_the_same(stl_dir):
    # bracket_mm.stl is text; bracket_in.stl is binary (same part in inches)
    ascii_tris = read_stl(str(stl_dir / "bracket_mm.stl"))
    binary_tris = read_stl(str(stl_dir / "bracket_in.stl"))
    assert check_stl(str(stl_dir / "bracket_mm.stl"))[1] == pytest.approx(27500)
    assert check_stl(str(stl_dir / "bracket_in.stl"))[1] * 25.4**3 == pytest.approx(27500, rel=1e-5)
    assert ascii_tris.shape[1:] == binary_tris.shape[1:] == (3, 3)


# --- TetMesh: face numbering ------------------------------------------------------------

def test_face_triangles_point_outward_with_correct_midside_nodes(meshed):
    _, mesh = meshed["plate_hole_mm.stl"]
    faces = mesh.boundary_faces
    tri = mesh.face_tri6(faces)
    a, b, c = (mesh.nodes[tri[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    element_center = mesh.nodes[mesh.elements[faces[:, 0], :4]].mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", normal, (a + b + c) / 3 - element_center) > 0)
    # mid-side nodes 3, 4, 5 sit on edges c0-c1, c1-c2, c2-c0
    X = mesh.nodes
    for m, (p, q) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0))):
        assert np.allclose(X[tri[:, m]], 0.5 * (X[tri[:, p]] + X[tri[:, q]]))


def test_exterior_surface_equals_boundary(meshed):
    _, mesh = meshed["bracket_mm.stl"]
    ext = {tuple(f) for f in mesh.surfaces["EXTERIOR"]}
    assert ext == {tuple(f) for f in mesh.boundary_faces}


def test_tetmesh_rejects_4_node_elements():
    with pytest.raises(ValueError, match="10-node"):
        TetMesh(np.zeros((4, 3)), np.array([[0, 1, 2, 3]]))


def test_face_tri6_table_uses_each_face_once():
    # each face: 3 distinct corners from 0..3 and 3 distinct mid-side nodes from 4..9
    for row in FACE_TRI6:
        assert len(set(row[:3])) == 3 and set(row[:3]) <= {0, 1, 2, 3}
        assert len(set(row[3:])) == 3 and set(row[3:]) <= set(range(4, 10))


# --- the checker catches broken meshes --------------------------------------------------

def test_checker_catches_inverted_element(meshed):
    _, mesh = meshed["bracket_mm.stl"]
    bad = mesh.elements.copy()
    bad[0] = bad[0][[0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]          # swap two corners: negative volume
    assert any("negative volume" in p for p in check_mesh(TetMesh(mesh.nodes, bad, mesh.surfaces)))


def test_checker_catches_missing_surface_face(meshed):
    _, mesh = meshed["bracket_mm.stl"]
    surfaces = dict(mesh.surfaces)
    surfaces["SURF_1"] = surfaces["SURF_1"][1:]
    assert any("do not match" in p for p in check_mesh(TetMesh(mesh.nodes, mesh.elements, surfaces)))


# --- the .inp reader on hand-written files -----------------------------------------------

ONE_TET10 = """*HEADING
** length unit: mm
*NODE
10, 0, 0, 0
20, 1, 0, 0
30, 0, 1, 0
40, 0, 0, 1
50, 0.5, 0, 0
60, 0.5, 0.5, 0
70, 0, 0.5, 0
80, 0, 0, 0.5
90, 0.5, 0, 0.5
100, 0, 0.5, 0.5
*ELEMENT, TYPE=C3D10, ELSET=PART
7, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100
*NSET, NSET=BASE, GENERATE
10, 30, 10
*SURFACE, TYPE=ELEMENT, NAME=BOTTOM
PART, S1
*SURFACE, TYPE=ELEMENT, NAME=ALIAS
BOTTOM
*MATERIAL, NAME=IGNORED
*ELASTIC
200000, 0.3
"""


def test_reader_handles_any_ids_generate_and_nested_surfaces(tmp_path):
    p = tmp_path / "one.inp"
    p.write_text(ONE_TET10)
    mesh = read_inp(p)
    assert mesh.n_nodes == 10 and mesh.n_elements == 1
    assert mesh.elements[0].tolist() == list(range(10))         # ids 10..100 -> indices 0..9
    assert mesh.node_sets["BASE"].tolist() == [0, 1, 2]
    assert mesh.surfaces["BOTTOM"].tolist() == [[0, 0]]
    assert mesh.surfaces["ALIAS"].tolist() == [[0, 0]]
    assert mesh.units == "mm"
    assert mesh.volumes()[0] == pytest.approx(1 / 6)
    # the bottom face (z = 0) points down, out of the element
    info = mesh.surface_info("BOTTOM")
    assert np.allclose(info["normal"], (0, 0, -1)) and info["area"] == pytest.approx(0.5)


def test_reader_refuses_linear_tets(tmp_path):
    p = tmp_path / "c3d4.inp"
    p.write_text("*NODE\n1,0,0,0\n2,1,0,0\n3,0,1,0\n4,0,0,1\n*ELEMENT, TYPE=C3D4\n1,1,2,3,4\n")
    with pytest.raises(InpError, match="C3D4.*10-node"):
        read_inp(p)


def test_reader_reports_missing_node(tmp_path):
    p = tmp_path / "bad.inp"
    p.write_text(ONE_TET10.replace("7, 10, 20, 30", "7, 10, 20, 999"))
    with pytest.raises(InpError, match="node 999"):
        read_inp(p)
