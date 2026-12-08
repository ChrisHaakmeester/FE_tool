"""
fea_visual_demo.py - a self-contained FEA example WITH colour plots.
Needs only numpy and matplotlib:   pip install numpy matplotlib

Problem: a steel cantilever beam (clamped at the left end) with a downward
force on the free end. Run it:   python fea_visual_demo.py
You get numbers in the terminal and two 3D plots you can rotate with the mouse.
Change the settings in section 1 and run it again.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

# ---------------------------------------------------------------------------
# 1. SETTINGS (change these!)
# ---------------------------------------------------------------------------
L, W, H = 0.200, 0.020, 0.020      # beam length, width, height in METRES
divisions = (24, 3, 3)             # how many cells along x, y, z (more = finer mesh, slower)
E, nu = 200e9, 0.3                 # steel: Young's modulus (Pa), Poisson's ratio
yield_strength = 250e6             # Pa, used for the safety factor
P = 500.0                          # downward force on the free end, newtons

# ---------------------------------------------------------------------------
# 2. THE MESH: a block cut into little boxes, each box split into 6 tetrahedra
# ---------------------------------------------------------------------------
nx, ny, nz = divisions
xs, ys, zs = np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1), np.linspace(0, H, nz + 1)
gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])   # every corner point: x, y, z


def node_id(i, j, k):  # number of the node at grid position (i, j, k)
    return i + (nx + 1) * (j + (ny + 1) * k)


# The 6 tets that fill one box (numbers = which of the box's 8 corners to use).
SIX_TETS = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])
i, j, k = (a.ravel() for a in np.meshgrid(range(nx), range(ny), range(nz), indexing="ij"))
box_corners = np.stack([node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k), node_id(i, j + 1, k),
                        node_id(i, j, k + 1), node_id(i + 1, j, k + 1), node_id(i + 1, j + 1, k + 1),
                        node_id(i, j + 1, k + 1)], axis=1)
elements = box_corners[:, SIX_TETS].reshape(-1, 4)               # each row: 4 node numbers of one tet

for e in range(len(elements)):                                   # fix any "inside out" tet
    c = nodes[elements[e]]
    if np.linalg.det(c[1:] - c[0]) < 0:
        elements[e, [1, 2]] = elements[e, [2, 1]]

n_nodes, n_dofs = len(nodes), 3 * len(nodes)                     # DOF number = 3 * node + axis (x=0, y=1, z=2)

# ---------------------------------------------------------------------------
# 3. THE MATERIAL: the 6x6 matrix D that turns strain into stress
#    order of the 6 numbers: [xx, yy, zz, yz, xz, xy]
# ---------------------------------------------------------------------------
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))
D = np.zeros((6, 6))
D[:3, :3] = lam
D[range(3), range(3)] += 2 * mu
D[range(3, 6), range(3, 6)] = mu


# ---------------------------------------------------------------------------
# 4. ONE TETRAHEDRON: its strain matrix B and its stiffness (a 12x12 "spring table")
# ---------------------------------------------------------------------------
def tet_matrices(corner_xyz):
    edges = corner_xyz[1:] - corner_xyz[0]
    volume = np.linalg.det(edges) / 6.0
    dN_ref = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    grads = dN_ref @ np.linalg.inv(edges).T
    B = np.zeros((6, 12))   # strain (6 numbers) = B @ displacements of the 4 corners (12 numbers)
    for a in range(4):
        gx_, gy_, gz_ = grads[a]
        B[:, 3 * a:3 * a + 3] = [[gx_, 0, 0], [0, gy_, 0], [0, 0, gz_], [0, gz_, gy_], [gz_, 0, gx_], [gy_, gx_, 0]]
    return volume, B, volume * B.T @ D @ B


def tet_dofs(tet):
    return [3 * n + axis for n in tet for axis in range(3)]


# ---------------------------------------------------------------------------
# 5. ASSEMBLE the whole beam's stiffness, apply loads and supports, SOLVE
# ---------------------------------------------------------------------------
K = np.zeros((n_dofs, n_dofs))
for tet in elements:
    K[np.ix_(tet_dofs(tet), tet_dofs(tet))] += tet_matrices(nodes[tet])[2]

right_end = np.where(np.isclose(nodes[:, 0], L))[0]
f = np.zeros(n_dofs)
f[3 * right_end + 2] = -P / len(right_end)          # the downward force, shared by the right-end nodes

left_end = np.where(np.isclose(nodes[:, 0], 0))[0]  # the clamped end: no motion in x, y or z
fixed = (3 * left_end[:, None] + np.arange(3)).ravel()
free = np.setdiff1d(np.arange(n_dofs), fixed)

u = np.zeros(n_dofs)
u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])   # K u = f
disp = u.reshape(-1, 3)                                      # displacement (x, y, z) of each node

# ---------------------------------------------------------------------------
# 6. STRESS in every tet, then von Mises (one number: how hard the material is working)
# ---------------------------------------------------------------------------
vm = np.zeros(len(elements))
volumes = np.zeros(len(elements))
for e, tet in enumerate(elements):
    volumes[e], B, _ = tet_matrices(nodes[tet])
    s = D @ (B @ u[tet_dofs(tet)])                  # 6 stresses in this tet
    sxx, syy, szz, syz, sxz, sxy = s
    vm[e] = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (syz**2 + sxz**2 + sxy**2))

# Smooth to the nodes (volume-weighted average of the tets touching each node) so colours look continuous.
num = np.bincount(elements.ravel(), weights=np.repeat(vm * volumes, 4), minlength=n_nodes)
den = np.bincount(elements.ravel(), weights=np.repeat(volumes, 4), minlength=n_nodes)
node_vm = num / den
node_disp = np.linalg.norm(disp, axis=1)

# ---------------------------------------------------------------------------
# 7. THE OUTSIDE SKIN of the beam (triangles that belong to only one tet), for drawing
# ---------------------------------------------------------------------------
local = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])   # 4 faces of a tet; row k faces away from corner k
tri = elements[:, local].reshape(-1, 3)
p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
points_inward = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), nodes[elements.reshape(-1)] - p0) > 0
tri[points_inward] = tri[points_inward][:, [0, 2, 1]]
key = np.sort(tri, axis=1)
key = (key[:, 0] * n_nodes + key[:, 1]) * n_nodes + key[:, 2]
_, first, count = np.unique(key, return_index=True, return_counts=True)
skin = tri[first[count == 1]]


# ---------------------------------------------------------------------------
# 8. DRAW IT
# ---------------------------------------------------------------------------
def plot_field(values, label, scale):
    """Colour the deformed beam by `values` (one number per node). `scale` magnifies the bending."""
    deformed = nodes + scale * disp
    norm, cmap = Normalize(values.min(), values.max()), plt.get_cmap("turbo")
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(deformed[skin], facecolors=cmap(norm(values[skin].mean(axis=1))),
                                         edgecolor=(0, 0, 0, 0.25), linewidths=0.3))
    lo, hi = nodes.min(axis=0), nodes.max(axis=0)       # dashed box = where the beam was before loading
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.count_nonzero(c[a] != c[b]) == 1]
    ax.add_collection3d(Line3DCollection([c[list(e)] for e in edges], colors="gray", linestyles="dashed", linewidths=0.8))
    allpts = np.vstack([deformed, c])
    mn, mx = allpts.min(axis=0), allpts.max(axis=0)
    ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1], mx[1]); ax.set_zlim(mn[2], mx[2])
    ax.set_box_aspect(mx - mn, zoom=1.25)
    ax.locator_params(axis="x", nbins=5); ax.locator_params(axis="y", nbins=2); ax.locator_params(axis="z", nbins=3)
    ax.set_xlabel("x (m)", labelpad=22); ax.set_ylabel("y (m)", labelpad=6); ax.set_zlabel("z (m)", labelpad=-2)
    ax.view_init(elev=22, azim=-60)
    ax.set_title(f"{label.split(' (')[0]}  -  deformation magnified x{scale:,.0f}")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.55, pad=0.2, label=label)
    return fig


magnify = 0.1 * max(L, W, H) / node_disp.max()       # biggest motion drawn as 10% of the beam size
plot_field(node_vm * 1e-6, "von Mises stress (MPa)", magnify).savefig("stress.png", dpi=150, bbox_inches="tight")
plot_field(node_disp * 1e3, "displacement magnitude (mm)", magnify).savefig("displacement.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------------------
# 9. THE NUMBERS, compared with beam theory
# ---------------------------------------------------------------------------
I = W * H**3 / 12                                                 # second moment of area of the cross-section
theory_tip = P * L**3 / (3 * E * I)                               # textbook tip deflection
theory_stress = P * L * (H / 2) / I                               # textbook stress at the clamped end
worst = vm.argmax()
print(f"Mesh: {n_nodes} nodes, {len(elements)} tetrahedra, {n_dofs} DOFs")
print(f"Tip deflection:   solver {abs(disp[right_end, 2]).mean() * 1e3:.3f} mm   |  beam theory {theory_tip * 1e3:.3f} mm")
print(f"Max von Mises:    solver {vm.max() * 1e-6:.1f} MPa   |  beam theory {theory_stress * 1e-6:.1f} MPa (at the clamped end)")
print(f"  worst element is near x={nodes[elements[worst]].mean(axis=0)[0] * 1e3:.1f} mm from the clamp")
print(f"Safety factor against yield: {yield_strength / vm.max():.2f}")
print("\nNote: the solver is noticeably too stiff in bending. That is expected: linear tetrahedra are")
print("known to be too stiff unless the mesh is fine. Try divisions = (40, 4, 4) (takes ~2 seconds) and watch")
print("it move closer to beam theory. This simple version stores the stiffness as a full dense table, so")
print("keep it under about 5,000 DOFs; the project's solver.py uses sparse matrices for bigger meshes.")
print("\nSaved stress.png and displacement.png. Close the plot windows to finish.")
plt.show()
