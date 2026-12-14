"""Boundary conditions on a Tet10 mesh.

Takes in a mesh (fe_tool.mesh.TetMesh, 10-node tetrahedra), lets the user pick faces/points and give
them fixed supports, displacements, forces or pressures, and returns fixed_dofs, fixed_values, f.
It never creates a mesh.

Faces are the mesher's named surfaces (SURF_1, SURF_2, ... in the .inp), so face numbers match the
mesh file and a curved face such as a hole is one face. Meshes without named surfaces (e.g. the
sample boxes) fall back to grouping the outside into flat faces.

Units: mm, N, MPa.  DOF index of node n, direction d (x=0, y=1, z=2) is 3*n + d.
Every node counts, mid-side nodes included: a fixed face fixes all of its nodes.
"""
from fe_tool.mesh import TetMesh
from .selection import (Selection, select_plane, select_box, select_sphere,
                        select_nearest, select_nodes)
from .model import BoundaryConditions, BuiltBCs, BCItem
from .faces import Face, find_faces, get_face, select_face
from .io import load_mesh, save_mesh, save_bc_arrays, load_bc_arrays

__all__ = ["TetMesh", "Selection", "select_plane", "select_box", "select_sphere", "select_nearest",
           "select_nodes", "BoundaryConditions", "BuiltBCs", "BCItem", "Face", "find_faces",
           "get_face", "select_face", "load_mesh", "save_mesh", "save_bc_arrays", "load_bc_arrays"]
