"""DEVELOPMENT ONLY: makes simple tetrahedral meshes for tests and demo files.
The boundary-condition package (fea_bc) never creates meshes; it only takes one in."""
import numpy as np
from fea_bc import Mesh

# 6 tetrahedra per hexahedron, all around the diagonal 0-6 (conforming between neighbouring cells)
_TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def make_box_mesh(size=(10.0, 10.0, 10.0), divisions=(1, 1, 1), origin=(0.0, 0.0, 0.0)) -> Mesh:
    nx, ny, nz = divisions
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, divisions))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]) + np.asarray(origin, dtype=float)

    def idx(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    elements = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                     idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
                for t in _TETS:
                    tet = [c[n] for n in t]
                    p = nodes[tet]
                    if np.linalg.det(p[1:] - p[0]) < 0:
                        tet[1], tet[2] = tet[2], tet[1]
                    elements.append(tet)
    return Mesh(nodes, np.array(elements))


def subset_mesh(mesh: Mesh, keep: np.ndarray) -> Mesh:
    elements = mesh.elements[keep]
    used = np.unique(elements)
    new_id = np.full(mesh.n_nodes, -1)
    new_id[used] = np.arange(len(used))
    return Mesh(mesh.nodes[used], new_id[elements])


def beam(length=60.0, width=10.0, height=10.0, cell=5.0) -> Mesh:
    div = tuple(max(1, round(s / cell)) for s in (length, width, height))
    return make_box_mesh((length, width, height), div)


def l_bracket(cell=5.0) -> Mesh:
    """Wide leg x 0..30, y 0..20; long leg x 30..60, y 0..10; 10 mm thick (z)."""
    box = make_box_mesh((60.0, 20.0, 10.0), (round(60 / cell), round(20 / cell), max(1, round(10 / cell))))
    centroids = box.nodes[box.elements].mean(axis=1)
    return subset_mesh(box, ~((centroids[:, 0] > 30.0) & (centroids[:, 1] > 10.0)))
