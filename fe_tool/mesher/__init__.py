"""Meshing: STL -> 10-node tetrahedra (gmsh) -> Abaqus .inp -> TetMesh.

    from fe_tool.mesher import run, read_inp, check_mesh
    mesh_data, inp_path = run("part.stl", size=5, stl_unit="mm", out_unit="mm")
    mesh = read_inp(inp_path)                  # TetMesh, 0-based
    assert not check_mesh(mesh)

Nothing is imported until it is used, so reading an .inp does not need gmsh.
"""


def run(*args, **kwargs):
    from fe_tool.mesher.stl_to_inp import run as _run
    return _run(*args, **kwargs)


def read_inp(path):
    from fe_tool.mesher.inp import read_inp as _read_inp
    return _read_inp(path)


def check_mesh(mesh, straight_edges=True):
    from fe_tool.mesher.check import check_mesh as _check_mesh
    return _check_mesh(mesh, straight_edges)


__all__ = ["run", "read_inp", "check_mesh"]
