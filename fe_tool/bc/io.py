"""Reading a mesh that the meshing step made, and writing the result for the solver."""
from pathlib import Path

import numpy as np

from fe_tool.mesh import TetMesh as Mesh


def save_mesh(mesh: Mesh, path):
    """Write nodes and Tet10 elements to an .npz (no named surfaces; use the .inp for those)."""
    np.savez(path, nodes=mesh.nodes, elements=mesh.elements)


def load_mesh(path) -> Mesh:
    """Load a Tet10 mesh: an Abaqus .inp from the mesher (with its named faces), or an .npz with
    arrays 'nodes' (N, 3) and 'elements' (M, 10)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mesh file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".inp":
        from fe_tool.mesher.inp import read_inp
        return read_inp(path)
    if suffix == ".npz":
        data = np.load(path)
        if "nodes" not in data or "elements" not in data:
            raise ValueError(f"{path.name} must contain arrays called 'nodes' and 'elements'")
        return Mesh(data["nodes"], data["elements"])
    raise ValueError(f"{path.name}: use an .inp file from the mesher (or an .npz with nodes and elements)")


def save_bc_arrays(built, path):
    """Write what the solver needs: fixed_dofs, fixed_values, f  (from BoundaryConditions.build())."""
    np.savez(path, fixed_dofs=built.fixed_dofs, fixed_values=built.fixed_values, f=built.f)


def load_bc_arrays(path):
    from .model import BuiltBCs
    d = np.load(path)
    return BuiltBCs(d["fixed_dofs"], d["fixed_values"], d["f"])
