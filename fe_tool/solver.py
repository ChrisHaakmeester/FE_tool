"""Linear elastic static solver for 10-node tetrahedra (C3D10). numpy only.

    from fe_tool.solver import solve
    result = solve(mesh, material, bcs)          # bcs: BoundaryConditions or (fixed_dofs, fixed_values, f)
    result.von_mises                             # (N,) MPa at every node
    result.summary()

    python -m fe_tool.solver part.inp bcs.npz --material "Inconel 718"

Units: mm, N, MPa throughout. The mesh must be in mm (the mesher converts the STL to mm on import).

Method
  1. Element stiffness  Ke = sum over 4 Gauss points of  w * det(J) * B^T D B   (30 x 30).
     4 points integrate B^T D B exactly for straight-sided Tet10 (its strains are linear).
  2. Supports: a fixed dof c with value g moves g * K[:, c] to the right-hand side; its row and
     column become the identity. Done element by element, before assembly.
  3. Assembly and solve. The nodes are renumbered by reverse Cuthill-McKee levels: each level only
     touches the levels next to it, so grouping levels into blocks makes K block tridiagonal.
     Block Cholesky then needs memory and time in proportion to the part's cross-section, not its
     length, and uses numpy's dense linear algebra. (SciPy's sparse solvers would be the usual
     choice, but Windows Smart App Control blocks SciPy on some PCs.)
  4. Stresses at every node of every element from that element's (linear) strain field, averaged
     over the elements that share the node. von Mises from the averaged components.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from fe_tool.mesh import TetMesh

# ---------------------------------------------------------------------------
# Tet10 shape functions (natural coordinates xi, eta, zeta; L1 = 1 - xi - eta - zeta)
# ---------------------------------------------------------------------------
_EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]        # C3D10 mid-side nodes 4..9
_DL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)   # dL_i / d(xi, eta, zeta)


def shape_gradients(xi, eta, zeta) -> np.ndarray:
    """(10, 3) derivatives of the 10 shape functions with respect to (xi, eta, zeta)."""
    L = np.array([1 - xi - eta - zeta, xi, eta, zeta])
    dN = np.zeros((10, 3))
    for i in range(4):                                  # corner: N = L (2L - 1)
        dN[i] = (4 * L[i] - 1) * _DL[i]
    for k, (i, j) in enumerate(_EDGES):                 # mid-side: N = 4 Li Lj
        dN[4 + k] = 4 * (L[j] * _DL[i] + L[i] * _DL[j])
    return dN


# 4-point Gauss rule on the reference tetrahedron (exact for quadratics). Weights sum to 1/6.
_A, _B = 0.5854101966249685, 0.1381966011250105
GAUSS_POINTS = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])
GAUSS_WEIGHT = 1.0 / 24.0

# Natural coordinates of the 10 nodes (where nodal stresses are evaluated)
NODE_POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                        [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5], [.5, 0, .5], [0, .5, .5]])


class SolverError(ValueError):
    """The problem cannot be solved. The message says why, in words a user can act on."""


def _b_matrices(X_e: np.ndarray, dN: np.ndarray):
    """B (M, 6, 30) and det(J) (M,) at one natural point, for elements with node coordinates X_e (M, 10, 3).
    Strain order [xx, yy, zz, yz, xz, xy], engineering shear strains."""
    J = np.einsum("eai,aj->eij", X_e, dN)                # J_ij = dx_i / dxi_j
    det = np.linalg.det(J)
    G = np.einsum("aj,eji->eai", dN, np.linalg.inv(J))   # dN/dx  (M, 10, 3)
    gx, gy, gz = G[..., 0], G[..., 1], G[..., 2]
    B = np.zeros((len(X_e), 6, 30))
    B[:, 0, 0::3], B[:, 1, 1::3], B[:, 2, 2::3] = gx, gy, gz
    B[:, 3, 1::3], B[:, 3, 2::3] = gz, gy
    B[:, 4, 0::3], B[:, 4, 2::3] = gz, gx
    B[:, 5, 0::3], B[:, 5, 1::3] = gy, gx
    return B, det


def element_stiffness(mesh: TetMesh, D: np.ndarray) -> np.ndarray:
    """(M, 30, 30) stiffness of every element. Element dof order: node 0 x, y, z, node 1 x, y, z, ..."""
    X_e = mesh.nodes[mesh.elements]
    Ke = np.zeros((mesh.n_elements, 30, 30))
    for p in GAUSS_POINTS:
        B, det = _b_matrices(X_e, shape_gradients(*p))
        if (det <= 0).any():
            raise SolverError(f"{int((det <= 0).sum())} element(s) are inside out or flat (det J <= 0). "
                              "Re-mesh the part.")
        Ke += (GAUSS_WEIGHT * det)[:, None, None] * np.einsum("eki,kl,elj->eij", B, D, B, optimize=True)
    return Ke


# ---------------------------------------------------------------------------
# Node numbering: reverse Cuthill-McKee levels -> blocks
# ---------------------------------------------------------------------------
def _node_graph(n_nodes, elements):
    i, j = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
    keep = i != j
    pairs = np.unique(np.column_stack([elements[:, i[keep]].ravel(), elements[:, j[keep]].ravel()]), axis=0)
    ptr = np.searchsorted(pairs[:, 0], np.arange(n_nodes + 1))
    return ptr, pairs[:, 1]


def level_blocks(mesh: TetMesh, min_block_dofs: int = 300):
    """Node order and block boundaries such that K is block tridiagonal.

    Breadth-first levels from a node at one end of the part (Cuthill-McKee): an element's nodes are
    all connected to each other, so they lie in at most two neighbouring levels. Consecutive levels
    are merged until a block has at least `min_block_dofs` dofs (bigger blocks use the CPU better).
    Returns (order (N,) node ids, starts (B+1,) block start positions in that order)."""
    n = mesh.n_nodes
    ptr, nbr = _node_graph(n, mesh.elements)
    X = mesh.nodes - mesh.nodes.mean(axis=0)
    axis = np.linalg.svd(X, full_matrices=False)[2][0]     # the part's longest direction
    level = np.full(n, -1)
    order = []
    for start in np.argsort(X @ axis):                     # the loop handles parts in several pieces
        if level[start] >= 0:
            continue
        base = level.max() + 1
        level[start] = base
        q = deque([start])
        while q:
            v = q.popleft()
            order.append(v)
            nb = nbr[ptr[v]:ptr[v + 1]]
            nb = nb[level[nb] < 0]
            level[nb] = level[v] + 1
            q.extend(nb.tolist())
    order = np.array(order)
    counts = np.bincount(level, minlength=level.max() + 1)
    starts, size = [0], 0
    for c in counts:
        size += c
        if 3 * size >= min_block_dofs:
            starts.append(starts[-1] + size)
            size = 0
    if size:
        starts.append(starts[-1] + size)
    return order, np.array(starts)


# ---------------------------------------------------------------------------
# Block tridiagonal symmetric positive definite solver
# ---------------------------------------------------------------------------
class BlockTridiagonal:
    """K = L L^T with L block lower bidiagonal: diagonal blocks L_kk, below them L_(k+1),k.

    Each L_kk is inverted once (it is needed for the next block anyway), so the forward and back
    substitutions are matrix-vector products. Only inv(L_kk) and L_(k+1),k are kept."""
    PIVOT_TOL = 1e-10
    SINGULAR = ("The stiffness matrix is singular: the part can still move or spin. "
                "Add supports (see the boundary-condition warnings).")

    def __init__(self, diag: list, upper: list):
        """diag[k]: (s_k, s_k) block K_kk.  upper[k]: (s_k, s_(k+1)) block K_k,(k+1)."""
        self.Linv, self.Lsub = [], []
        prev_sub = None
        for k, A in enumerate(diag):
            S = A if prev_sub is None else A - prev_sub @ prev_sub.T
            try:
                Lk = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                raise SolverError(self.SINGULAR) from None
            # A part that can still move gives a zero pivot. Rounding can leave it slightly positive
            # instead of negative (then Cholesky does not fail), so also check how much of each
            # diagonal entry is left after elimination: about 1e-15 for a free motion, above 1e-6
            # for a supported part, even a long slender one.
            if (np.diag(Lk) ** 2 < self.PIVOT_TOL * np.abs(np.diag(A))).any():
                raise SolverError(self.SINGULAR)
            Li = np.linalg.inv(Lk)
            self.Linv.append(Li)
            if k < len(upper):
                prev_sub = (Li @ upper[k]).T                   # L_(k+1),k = (L_kk^-1 K_k,(k+1))^T
                self.Lsub.append(prev_sub)

    def solve(self, f_blocks: list) -> list:
        z = []
        for k, fk in enumerate(f_blocks):                      # L z = f
            r = fk if k == 0 else fk - self.Lsub[k - 1] @ z[k - 1]
            z.append(self.Linv[k] @ r)
        x = [None] * len(z)
        for k in range(len(z) - 1, -1, -1):                    # L^T x = z
            r = z[k] if k == len(z) - 1 else z[k] - self.Lsub[k].T @ x[k + 1]
            x[k] = self.Linv[k].T @ r
        return x


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def von_mises(s: np.ndarray) -> np.ndarray:
    """von Mises stress from (..., 6) stresses [xx, yy, zz, yz, xz, xy]."""
    sxx, syy, szz, syz, sxz, sxy = np.moveaxis(s, -1, 0)
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3.0 * (syz ** 2 + sxz ** 2 + sxy ** 2))


@dataclass
class Result:
    mesh: TetMesh
    material: object
    displacement: np.ndarray        # (N, 3) mm
    stress: np.ndarray              # (N, 6) MPa, averaged at the nodes, [xx, yy, zz, yz, xz, xy]
    von_mises: np.ndarray           # (N,) MPa
    reactions: np.ndarray           # (N, 3) N, support forces (zero away from supports)
    applied: np.ndarray             # (N, 3) N, applied nodal forces
    info: dict = field(default_factory=dict)

    @property
    def max_von_mises(self) -> float:
        return float(self.von_mises.max())

    @property
    def max_von_mises_node(self) -> int:
        return int(np.argmax(self.von_mises))

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def safety_factor(self) -> float:
        """Yield strength / max von Mises stress (infinite if there is no stress)."""
        vm = self.max_von_mises
        return float("inf") if vm == 0 else self.material.yield_strength / vm

    def summary(self) -> str:
        n = self.max_von_mises_node
        x, y, z = self.mesh.nodes[n]
        R, F = self.reactions.sum(axis=0), self.applied.sum(axis=0)
        lines = [
            f"Material: {self.material.name}  (E = {self.material.E:g} MPa, nu = {self.material.nu:g}, "
            f"yield = {self.material.yield_strength:g} MPa)",
            f"Mesh: {self.mesh.n_nodes} nodes, {self.mesh.n_elements} Tet10 elements, {self.mesh.n_dofs} dofs",
            f"Max displacement: {self.max_displacement:.6g} mm",
            f"Max von Mises stress: {self.max_von_mises:.6g} MPa at node {n} ({x:.4g}, {y:.4g}, {z:.4g}) mm",
            f"Safety factor against yield: {self.safety_factor:.3g}",
            f"Applied force total: ({F[0]:.6g}, {F[1]:.6g}, {F[2]:.6g}) N",
            f"Reaction total:      ({R[0]:.6g}, {R[1]:.6g}, {R[2]:.6g}) N",
            f"Solved in {self.info.get('seconds', 0):.2f} s ({self.info.get('blocks', 0)} blocks, "
            f"largest {self.info.get('largest_block', 0)} dofs)",
        ]
        if self.safety_factor < 1:
            lines.append("WARNING: the max stress is above the yield strength: the part yields "
                         "(this linear model is no longer accurate beyond yield).")
        return "\n".join(lines)

    def save(self, path):
        np.savez(path, nodes=self.mesh.nodes, elements=self.mesh.elements, displacement=self.displacement,
                 stress=self.stress, von_mises=self.von_mises, reactions=self.reactions, applied=self.applied)


# ---------------------------------------------------------------------------
# The solve
# ---------------------------------------------------------------------------
MAX_BLOCK_MEMORY_GB = 6.0


def solve(mesh: TetMesh, material, bcs) -> Result:
    """Static linear elastic solve. `bcs` is a BoundaryConditions or (fixed_dofs, fixed_values, f)."""
    t0 = time.perf_counter()
    if mesh.units not in ("mm", ""):
        raise SolverError(f"The mesh is in {mesh.units}, but the solver works in mm, N, MPa. "
                          "Re-mesh with the output unit set to mm (choose the STL's own unit on import).")
    fixed_dofs, fixed_values, f = bcs.build() if hasattr(bcs, "build") else bcs
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_values = np.asarray(fixed_values, dtype=float)
    f = np.asarray(f, dtype=float).copy()
    n_dofs = mesh.n_dofs
    if f.shape != (n_dofs,):
        raise SolverError(f"The force vector has {f.size} entries but the mesh has {n_dofs} dofs: "
                          "the boundary conditions were made for a different mesh.")
    if len(fixed_dofs) == 0:
        raise SolverError("There are no supports: the part can move freely. Fix at least one face.")

    D = material.D
    Ke = element_stiffness(mesh, D)
    edofs = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(-1, 30)    # (M, 30) global dofs

    # supports: move K[:, c] * g to the right-hand side, then zero row and column c (element by element)
    is_fixed = np.zeros(n_dofs, bool)
    is_fixed[fixed_dofs] = True
    g = np.zeros(n_dofs)
    g[fixed_dofs] = fixed_values
    applied = f.copy()
    if np.any(fixed_values):
        f -= np.bincount(edofs.ravel(), weights=np.einsum("eij,ej->ei", Ke, g[edofs]).ravel(), minlength=n_dofs)
    fixed_e = is_fixed[edofs]                                                  # (M, 30)
    Kc = Ke.copy()
    Kc[fixed_e[:, :, None] | fixed_e[:, None, :]] = 0.0

    # renumber into block tridiagonal form
    order, starts = level_blocks(mesh)
    node_pos = np.empty(mesh.n_nodes, dtype=np.int64)
    node_pos[order] = np.arange(mesh.n_nodes)
    dof_pos = (3 * node_pos[:, None] + np.arange(3)).ravel()                  # new position of each dof
    dstarts = 3 * starts
    sizes = np.diff(dstarts)
    memory_gb = 8 * (sizes ** 2).sum() * 2 / 1e9
    if memory_gb > MAX_BLOCK_MEMORY_GB:
        raise SolverError(f"This mesh needs about {memory_gb:.1f} GB of memory to solve. "
                          "Use a larger element size.")
    block_of = np.searchsorted(dstarts, np.arange(n_dofs), side="right") - 1  # block of each NEW position
    local = np.arange(n_dofs) - dstarts[block_of]

    # assemble the diagonal and upper blocks into one flat buffer
    diag_off = np.concatenate([[0], np.cumsum(sizes ** 2)])
    up_off = diag_off[-1] + np.concatenate([[0], np.cumsum(sizes[:-1] * sizes[1:])])
    pi = dof_pos[edofs][:, :, None].repeat(30, axis=2).ravel()
    pj = dof_pos[edofs][:, None, :].repeat(30, axis=1).ravel()
    vals = Kc.ravel()
    bi, bj = block_of[pi], block_of[pj]
    li, lj = local[pi], local[pj]
    same = bi == bj
    up = bj == bi + 1                                   # (bi, bi+1) blocks; (bi+1, bi) entries are their mirror
    if np.any(np.abs(bi - bj) > 1):
        raise SolverError("Internal error: the node numbering is not block tridiagonal.")
    flat_index = np.concatenate([diag_off[bi[same]] + li[same] * sizes[bi[same]] + lj[same],
                                 up_off[bi[up]] + li[up] * sizes[bj[up]] + lj[up]])
    flat = np.bincount(flat_index, weights=np.concatenate([vals[same], vals[up]]),
                       minlength=int(up_off[-1]))
    diag = [flat[diag_off[k]:diag_off[k + 1]].reshape(sizes[k], sizes[k]) for k in range(len(sizes))]
    upper = [flat[up_off[k]:up_off[k + 1]].reshape(sizes[k], sizes[k + 1]) for k in range(len(sizes) - 1)]
    fixed_pos = dof_pos[fixed_dofs]
    for p in fixed_pos:                                 # identity rows/columns for the supports
        diag[block_of[p]][local[p], local[p]] = 1.0

    rhs = np.empty(n_dofs)
    rhs[dof_pos] = f
    rhs[fixed_pos] = fixed_values
    factor = BlockTridiagonal(diag, upper)
    del diag, upper, flat, flat_index, pi, pj, vals, bi, bj, li, lj, same, up, Kc      # free memory
    x = np.concatenate(factor.solve([rhs[dstarts[k]:dstarts[k + 1]] for k in range(len(sizes))]))
    del factor
    u = x[dof_pos]
    u[fixed_dofs] = fixed_values                        # exact

    # reactions: K u - f_applied, from the unmodified element matrices
    Ku = np.bincount(edofs.ravel(), weights=np.einsum("eij,ej->ei", Ke, u[edofs]).ravel(), minlength=n_dofs)
    reactions = np.where(is_fixed, Ku - applied, 0.0)

    # stresses at the nodes of each element, averaged over the elements sharing a node
    X_e = mesh.nodes[mesh.elements]
    u_e = u[edofs]
    nodal = np.zeros((mesh.n_nodes, 6))
    for a, p in enumerate(NODE_POINTS):
        B, _ = _b_matrices(X_e, shape_gradients(*p))
        s = np.einsum("kl,elj,ej->ek", D, B, u_e, optimize=True)                              # (M, 6) at local node a
        np.add.at(nodal, mesh.elements[:, a], s)
    nodal /= np.bincount(mesh.elements.ravel(), minlength=mesh.n_nodes)[:, None]

    return Result(mesh, material, u.reshape(-1, 3), nodal, von_mises(nodal), reactions.reshape(-1, 3),
                  applied.reshape(-1, 3),
                  info={"seconds": time.perf_counter() - t0, "blocks": len(sizes),
                        "largest_block": int(sizes.max()), "memory_gb": memory_gb})


def main(argv=None):
    import argparse
    from fe_tool.bc.io import load_bc_arrays
    from fe_tool.materials import Material, MaterialError, preset_names
    from fe_tool.mesher.inp import read_inp
    ap = argparse.ArgumentParser(description="Solve a Tet10 mesh with boundary conditions from the BC picker.")
    ap.add_argument("mesh", help="the .inp the mesher wrote")
    ap.add_argument("bcs", help="the .npz saved by the BC picker (fixed_dofs, fixed_values, f)")
    ap.add_argument("--material", default=preset_names()[0], help=f"one of: {', '.join(preset_names())}")
    ap.add_argument("-o", "--output", help="save displacements and stresses to this .npz")
    a = ap.parse_args(argv)
    try:
        result = solve(read_inp(a.mesh), Material.preset(a.material), load_bc_arrays(a.bcs))
    except (SolverError, MaterialError) as err:
        print(f"ERROR: {err}")
        return 1
    print(result.summary())
    if a.output:
        result.save(a.output)
        print(f"Saved {a.output}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
