"""Reading a mesh that someone else made, and writing the result for the solver."""
from pathlib import Path
import numpy as np
from .mesh import Mesh


def save_mesh(mesh: Mesh, path):
    np.savez(path, nodes=mesh.nodes, elements=mesh.elements)


def load_mesh(path) -> Mesh:
    """Load a tetrahedral mesh.  .npz (arrays 'nodes' (N,3) and 'elements' (M,4)), or any file
    PyVista can read (.vtu, .vtk, and .msh from Gmsh if `pip install meshio`)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mesh file not found: {path}")
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        if "nodes" not in data or "elements" not in data:
            raise ValueError(f"{path.name} must contain arrays called 'nodes' and 'elements'")
        return Mesh(data["nodes"], data["elements"])
    import pyvista as pv
    grid = pv.read(str(path))
    tets = getattr(grid, "cells_dict", {}).get(pv.CellType.TETRA)
    if tets is None or len(tets) == 0:
        raise ValueError(f"{path.name} has no tetrahedra (4-node solid elements)")
    return Mesh(np.asarray(grid.points), np.asarray(tets))


def save_bc_arrays(built, path):
    """Write what the solver needs: fixed_dofs, fixed_values, f  (from BoundaryConditions.build())."""
    np.savez(path, fixed_dofs=built.fixed_dofs, fixed_values=built.fixed_values, f=built.f)


def load_bc_arrays(path):
    from .model import BuiltBCs
    d = np.load(path)
    return BuiltBCs(d["fixed_dofs"], d["fixed_values"], d["f"])
