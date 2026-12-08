"""
fea_demo.py - a tiny, self-contained FEA example.   Needs only numpy.

Problem: a steel bar, 100 mm long, with a 10 mm x 10 mm square cross-section.
The left end is held and the right end is pulled with 1000 N.
Question: how far do the nodes move, and how much stress is in the bar?

Run it:   python fea_demo.py
Every step is written out in the open, so you can read it top to bottom.
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1. THE MESH: the shape, chopped into tetrahedra (little 4-cornered pyramids)
# ---------------------------------------------------------------------------
L, W, H = 0.100, 0.010, 0.010  # length, width, height in METRES

# Each row is one node (a corner point): [x, y, z].
nodes = np.array([
    [0, 0, 0],  # node 0
    [L, 0, 0],  # node 1
    [L, W, 0],  # node 2
    [0, W, 0],  # node 3
    [0, 0, H],  # node 4
    [L, 0, H],  # node 5
    [L, W, H],  # node 6
    [0, W, H],  # node 7
], dtype=float)

# Each row is one tetrahedron: the numbers of its 4 corner nodes.
# These 6 tets together fill the whole bar.
elements = np.array([
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
])

# A tet whose corners are listed "inside out" has negative volume. Fix any such tet.
for e in range(len(elements)):
    corners = nodes[elements[e]]
    if np.linalg.det(corners[1:] - corners[0]) < 0:
        elements[e, [1, 2]] = elements[e, [2, 1]]  # swap two corners

n_nodes = len(nodes)
n_dofs = 3 * n_nodes  # every node can move in x, y and z -> 3 "degrees of freedom"
# Numbering rule:  DOF number = 3 * node + axis   (axis: 0 = x, 1 = y, 2 = z)
# e.g. node 2 moving in y  ->  3*2 + 1 = DOF 7

# ---------------------------------------------------------------------------
# 2. THE MATERIAL: steel
# ---------------------------------------------------------------------------
E = 200e9   # Young's modulus (Pa): how stiff it is
nu = 0.3    # Poisson's ratio: how much it thins sideways when stretched

# Turn E and nu into the 6x6 matrix D that links strain to stress:  stress = D @ strain
# The 6 numbers are ordered [xx, yy, zz, yz, xz, xy].
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))  # shear modulus
D = np.zeros((6, 6))
D[:3, :3] = lam
D[range(3), range(3)] += 2 * mu
D[range(3, 6), range(3, 6)] = mu

# ---------------------------------------------------------------------------
# 3. ONE ELEMENT: the stiffness of a single tetrahedron
#    (think of it as a tiny 12x12 "spring table": push these 12 DOFs, get these forces)
# ---------------------------------------------------------------------------
def element_stiffness(corner_xyz):
    """corner_xyz is a 4x3 array: the x, y, z of the tet's 4 corners."""
    edges = corner_xyz[1:] - corner_xyz[0]       # 3 edge vectors from corner 0
    volume = np.linalg.det(edges) / 6.0
    # How each corner's "influence" changes in x, y, z (gradients of shape functions):
    dN_reference = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    grads = dN_reference @ np.linalg.inv(edges).T  # 4x3
    # B turns the 12 corner displacements into the 6 strains of this element:  strain = B @ u
    B = np.zeros((6, 12))
    for i in range(4):
        gx, gy, gz = grads[i]
        B[:, 3 * i:3 * i + 3] = [[gx, 0, 0],
                                 [0, gy, 0],
                                 [0, 0, gz],
                                 [0, gz, gy],
                                 [gz, 0, gx],
                                 [gy, gx, 0]]
    return volume * B.T @ D @ B, B

# ---------------------------------------------------------------------------
# 4. ASSEMBLY: add every element's spring table into one big table K for the whole bar
# ---------------------------------------------------------------------------
K = np.zeros((n_dofs, n_dofs))
for tet in elements:
    Ke, _ = element_stiffness(nodes[tet])
    dofs = [3 * n + axis for n in tet for axis in range(3)]  # the 12 DOF numbers of this tet
    K[np.ix_(dofs, dofs)] += Ke

# ---------------------------------------------------------------------------
# 5. LOADS: the force on every DOF (newtons). Start with all zeros, then add the pull.
# ---------------------------------------------------------------------------
P = 1000.0  # total pull, newtons, in the +x direction
f = np.zeros(n_dofs)
# The right end (nodes 1, 2, 5, 6) is a square made of 2 triangles. Spreading a
# uniform pull over triangles gives the two nodes on the shared diagonal (1 and 6)
# twice the share of the others. Note it is NOT an even split.
f[3 * 1] = P / 3
f[3 * 6] = P / 3
f[3 * 2] = P / 6
f[3 * 5] = P / 6

# ---------------------------------------------------------------------------
# 6. SUPPORTS: which DOFs are forced to stay at zero
# ---------------------------------------------------------------------------
fixed = []
for n in [0, 3, 4, 7]:          # the left end (x = 0): no motion in x
    fixed.append(3 * n)
fixed += [3 * 0 + 1, 3 * 0 + 2]  # node 0 also can't move in y or z (stops the whole bar sliding)
fixed += [3 * 3 + 2]             # node 3 also can't move in z (stops the bar spinning about x)
# Note: the left end is still free to shrink sideways, as a real stretched bar would.
# Exactly 6 motions are blocked (3 slides + 3 spins), no more than needed to stop it floating.
free = [d for d in range(n_dofs) if d not in fixed]

# ---------------------------------------------------------------------------
# 7. SOLVE:  K u = f   for the free DOFs  (the fixed ones are known: they are 0)
# ---------------------------------------------------------------------------
u = np.zeros(n_dofs)
u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
reactions = (K @ u - f)  # force each support pushes back with (nonzero only at fixed DOFs)

# ---------------------------------------------------------------------------
# 8. RESULTS
# ---------------------------------------------------------------------------
print("DISPLACEMENT of each node (micrometres, 1 um = 0.000001 m)")
print("node      x        y        z")
for n in range(n_nodes):
    ux, uy, uz = u[3 * n:3 * n + 3] * 1e6
    print(f"  {n}   {ux:7.3f}  {uy:7.3f}  {uz:7.3f}")

A = W * H
expected = P * L / (A * E)  # textbook: stretch = P L / (A E)
print(f"\nStretch of the right end (solver): {u[3 * 1] * 1e6:.4f} um")
print(f"Stretch from the textbook P*L/(A*E): {expected * 1e6:.4f} um")

print(f"\nTotal force the left support pushes back with (x): {reactions[0::3].sum():.2f} N  (should be -{P:.0f})")

print("\nSTRESS in each element, xx component (pascals); textbook P/A =", f"{P / A:.0f}")
for i, tet in enumerate(elements):
    Ke, B = element_stiffness(nodes[tet])
    dofs = [3 * n + axis for n in tet for axis in range(3)]
    strain = B @ u[dofs]      # 6 strains in this element
    stress = D @ strain       # 6 stresses in this element
    print(f"  element {i}: {stress[0]:.0f} Pa")

assert np.isclose(u[3 * 1], expected, rtol=1e-6), "stretch does not match theory!"
print("\nAll checks passed.")