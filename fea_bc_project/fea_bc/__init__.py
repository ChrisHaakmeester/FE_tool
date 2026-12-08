"""Boundary-condition module for the FEA project.

Takes in a mesh (nodes + tetrahedra), lets the user pick faces/points and give them fixed
supports, displacements, forces or pressures, and returns fixed_dofs, fixed_values, f.
It never creates a mesh.

Units: mm, N, MPa.  DOF index of node n, direction d (x=0, y=1, z=2) is 3*n + d.
"""
from .mesh import Mesh
from .selection import (Selection, select_plane, select_box, select_sphere,
                        select_nearest, select_nodes)
from .model import BoundaryConditions, BuiltBCs, BCItem
from .faces import Face, find_faces, get_face, select_face
from .io import load_mesh, save_mesh, save_bc_arrays, load_bc_arrays

__all__ = ["Mesh", "Selection", "select_plane", "select_box", "select_sphere", "select_nearest",
           "select_nodes", "BoundaryConditions", "BuiltBCs", "BCItem", "Face", "find_faces",
           "get_face", "select_face", "load_mesh", "save_mesh", "save_bc_arrays", "load_bc_arrays"]
