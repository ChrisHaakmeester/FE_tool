"""Independent check of a Tet10 mesh, e.g. one written by stl_to_inp.py.

    python -m fe_tool.mesher.check part.inp

From Python:  problems = check_mesh(mesh)     # empty list = OK
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from fe_tool.mesh import TetMesh, FACE_CORNERS

EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]     # C3D10 nodes 4..9 sit on these edges


def check_mesh(mesh: TetMesh, straight_edges: bool = True) -> list[str]:
    """Return a list of problems; an empty list means the mesh passed every check.

    1. every element has positive volume
    2. (straight_edges) every mid-side node is at the middle of its edge, as stl_to_inp makes them
    3. the patch surfaces (all except EXTERIOR) cover the outside of the part exactly once
    4. EXTERIOR, if present, is every boundary face
    """
    problems = []
    X, E = mesh.nodes, mesh.elements
    size = np.linalg.norm(X.max(0) - X.min(0))

    vol = mesh.volumes()
    if (vol <= 0).any():
        problems.append(f"{int((vol <= 0).sum())} element(s) have zero or negative volume")

    if straight_edges:
        err = max(np.abs(X[E[:, 4 + k]] - 0.5 * (X[E[:, a]] + X[E[:, b]])).max() for k, (a, b) in enumerate(EDGES))
        if err > 1e-8 * size:
            problems.append(f"a mid-side node is {err:.3g} away from the middle of its edge (part size {size:.3g})")

    def key(faces):
        corners = E[faces[:, :1], FACE_CORNERS[faces[:, 1]]]
        return [tuple(k) for k in np.sort(corners, axis=1)]

    boundary = set(key(mesh.boundary_faces))
    patches = {k: v for k, v in mesh.surfaces.items() if k != "EXTERIOR"}
    if patches:
        count = Counter(k for faces in patches.values() for k in key(faces))
        if set(count) != boundary:
            missing, extra = len(boundary - set(count)), len(set(count) - boundary)
            problems.append(f"the surfaces do not match the outside of the part "
                            f"({missing} outside faces in no surface, {extra} surface faces not on the outside)")
        if count and max(count.values()) > 1:
            problems.append(f"{sum(c > 1 for c in count.values())} face(s) are in more than one surface")
    if "EXTERIOR" in mesh.surfaces and set(key(mesh.surfaces["EXTERIOR"])) != boundary:
        problems.append("surface EXTERIOR is not exactly the outside of the part")
    return problems


def main(argv=None):
    from fe_tool.mesher.inp import read_inp
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m fe_tool.mesher.check part.inp")
        return 2
    mesh = read_inp(argv[0])
    vol = mesh.volumes()
    print(f"{mesh.n_nodes} nodes, {mesh.n_elements} elements, {len(mesh.boundary_faces)} boundary faces, "
          f"{len([s for s in mesh.surfaces if s != 'EXTERIOR'])} surfaces")
    print(f"total volume {vol.sum():.6g} {mesh.units}^3, smallest element {vol.min():.3g}")
    problems = check_mesh(mesh)
    for p in problems:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
